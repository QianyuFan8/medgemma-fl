"""Label-independent raw-beta QC and frozen H&E pooling for risk exploration."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import digest


def manifest(path):
    frame = pd.read_csv(path, keep_default_na=False)
    if not frame.patient_id.is_unique:
        raise ValueError("One row per patient is required")
    return frame[frame.role.isin(["train", "target"])].copy()


def seal(out, cohort, rows, feature_ids, modality, provenance):
    rows.to_csv(out / "patients.csv", index=False)
    (out / "feature_ids.json").write_text(json.dumps(feature_ids))
    receipt = dict(modality=modality, cohort_sha256=digest(cohort), provenance=provenance,
                   files={name: digest(out / name) for name in ["patients.csv", "feature_ids.json", "X.npy"]})
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def cache_he(cohort, roots, output, reuse_cache=None):
    import h5py
    out = Path(output)
    rows = manifest(cohort)
    rows = rows[rows.he_available].copy()
    available = {}
    for root in roots:
        for path in sorted(Path(root).rglob("*.h5")):
            available.setdefault(path.stem, path)
    reused = {}
    if reuse_cache:
        old_rows, old_x, _, old_receipt = load_cache(reuse_cache)
        if old_receipt["modality"] != "he" or old_receipt["cohort_sha256"] != digest(cohort):
            raise ValueError("Reusable pooled features belong to a different modality/cohort")
        old_evidence = {r["patient_id"]: r for r in old_receipt["provenance"]["bags"]}
        for j, old in old_rows.iterrows():
            reused[old.patient_id] = (str(old.slide_id), old_x[j].copy(), old_evidence[old.patient_id])
    out.mkdir(parents=True, exist_ok=False)
    vectors, kept, coverage, evidence = [], [], [], []
    for i, row in rows.iterrows():
        path = available.get(str(row.slide_id))
        prior = reused.get(row.patient_id)
        if prior and prior[0] != str(row.slide_id):
            raise ValueError("Reusable pooled features have a different slide identity")
        coverage.append(dict(patient_id=row.patient_id, role=row.role, clinical_risk=row.clinical_risk,
                             sample_id=row.he_sample_id, slide_id=row.slide_id,
                             available=path is not None or prior is not None,
                             file=str(path) if path else "reused pooled feature" if prior else ""))
        pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
        if prior:
            vectors.append(prior[1])
            evidence.append(prior[2])
            kept.append(i)
            continue
        if path is None:
            continue
        with h5py.File(path, "r") as bag:
            if bag.attrs.get("model") != "hf-hub:bioptimus/H-optimus-1" or bag.attrs.get("norm") != "bioptimus":
                raise ValueError(f"Unverified encoder/normalization: {path}")
            feats = bag["feats"]
            if len(feats.shape) != 2 or feats.shape[0] < 1:
                raise ValueError(f"Empty/invalid feature bag: {path}")
            total = np.zeros(feats.shape[1], dtype=np.float64)
            for offset in range(0, len(feats), 1024):
                block = feats[offset:offset + 1024]
                if not np.isfinite(block).all():
                    raise ValueError(f"Nonfinite features: {path}")
                total += block.sum(axis=0, dtype=np.float64)
            vectors.append((total / len(feats)).astype(np.float32))
            evidence.append(dict(patient_id=row.patient_id, slide_id=row.slide_id, tiles=len(feats),
                                 source=str(path), sha256=digest(path), model=str(bag.attrs["model"])))
            kept.append(i)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    if not vectors:
        raise ValueError("No frozen features available; see coverage.csv")
    x = np.stack(vectors)
    np.save(out / "X.npy", x, allow_pickle=False)
    seal(out, cohort, rows.loc[kept], [f"embedding_{i}" for i in range(x.shape[1])], "he",
         dict(pooling="Arithmetic mean over all saved frozen tiles; no ABMIL weights",
              expected_train_patients=rows.loc[rows.role.eq("train"), "patient_id"].tolist(),
              expected_target_patients=rows.loc[rows.role.eq("target"), "patient_id"].tolist(),
              bags=evidence))
    return pd.DataFrame(coverage)


def cache_cpg(cohort, beta, output, detection=None):
    """Retain the entire raw CpG universe; feature selection happens during fitting."""
    out, beta = Path(output), Path(beta)
    rows = manifest(cohort)
    rows = rows[rows.cpg_available].copy()
    if not rows.sentrix_id.is_unique or rows.sentrix_id.eq("").any():
        raise ValueError("Expected unique reviewed arrays")
    header = pd.read_csv(beta, sep="\t", nrows=0).columns
    cols = [s + ".Ave_Beta" for s in rows.sentrix_id]
    if set(cols) - set(header):
        raise ValueError("Raw beta is missing planned arrays; do not substitute a fusion-selected table")
    probe_ids = pd.read_csv(beta, sep="\t", usecols=["TargetID"], dtype=str).TargetID
    keep = probe_ids.str.fullmatch(r"cg[0-9]+", na=False)
    probes = probe_ids[keep].tolist()
    if not probes or len(set(probes)) != len(probes):
        raise ValueError("Missing or duplicated probe IDs")
    detection = Path(detection) if detection else beta
    dheader = pd.read_csv(detection, sep="\t", nrows=0).columns
    dp = [s + ".Detection.Pval" if s + ".Detection.Pval" in dheader else s for s in rows.sentrix_id]
    if set(dp) - set(dheader):
        raise ValueError("Detection-p values are required; supply --detection for a separate TSV")
    if detection != beta:
        d_ids = pd.read_csv(detection, sep="\t", usecols=["TargetID"], dtype=str).TargetID
        if not probe_ids.equals(d_ids):
            raise ValueError("Detection-p probe order differs from beta")
    out.mkdir(parents=True, exist_ok=False)
    x = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype="float32", shape=(len(rows), len(probes)))
    dc = iter(pd.read_csv(detection, sep="\t", usecols=dp, chunksize=4096)) if detection != beta else None
    offset = 0
    usecols = ["TargetID"] + cols + ([] if dc else dp)
    for block in pd.read_csv(beta, sep="\t", usecols=usecols, chunksize=4096):
        det = next(dc) if dc else block
        valid = block.TargetID.astype(str).str.fullmatch(r"cg[0-9]+", na=False)
        b = block.loc[valid, cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        p = det.loc[valid, dp].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        b[(~np.isfinite(b)) | (b < 0) | (b > 1) | (~np.isfinite(p)) | (p < 0) | (p > .01)] = np.nan
        names = block.loc[valid, "TargetID"].tolist()
        if names != probes[offset:offset + len(names)]:
            raise ValueError("Raw probe order changed")
        x[:, offset:offset + len(b)] = b.T
        offset += len(b)
    x.flush()
    if offset != len(probes):
        raise ValueError("Incomplete raw matrix")
    missing = np.array([np.mean(~np.isfinite(row)) for row in x])
    qc = rows[["patient_id", "role", "sentrix_id"]].copy()
    qc["missing_fraction"] = missing
    qc.to_csv(out / "sample_qc.csv", index=False)
    if (missing > .2).any():
        raise ValueError("Sample QC failed; review sample_qc.csv before explicitly revising the cohort")
    seal(out, cohort, rows, probes, "cpg", dict(raw_beta_sha256=digest(beta), detection_sha256=digest(detection),
         feature_selection="None; training-fold variance filtering is performed by the estimator",
         detection_p_threshold=.01, maximum_sample_missing=.2,
         expected_train_patients=rows.loc[rows.role.eq("train"), "patient_id"].tolist(),
         expected_target_patients=rows.loc[rows.role.eq("target"), "patient_id"].tolist()))


def load_cache(path):
    root = Path(path)
    receipt = json.loads((root / "receipt.json").read_text())
    for name, expected in receipt["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed cached input: {name}")
    rows = pd.read_csv(root / "patients.csv", keep_default_na=False)
    x = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    features = json.loads((root / "feature_ids.json").read_text())
    if not rows.patient_id.is_unique or x.shape != (len(rows), len(features)):
        raise ValueError("Cache identity/shape mismatch")
    return rows, x, features, receipt
