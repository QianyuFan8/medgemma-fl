"""Patient-level clinical High/Low manifests from private COMET source files."""
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(frame):
    def value(x):
        if isinstance(x, str):
            x = x.strip()
            return "" if x.upper() in {"NA", "N/A", "NAN", "NONE"} else x
        return x
    return frame.map(value)


def slide_id(value):
    text = str(value).strip().removesuffix(".0") if pd.notna(value) else ""
    return "" if text.upper() in {"NA", "N/A", "NAN", "NONE"} else text


def integrate(comet, meta, clinical, mapping, filenames):
    """Never infer a risk label from fusion, AI scores, or the binary-risk column."""
    comet, meta, clinical, mapping = map(clean, (comet, meta, clinical, mapping))
    for frame, key in [(comet, "Sample ID"), (meta, "Sentrix_ID"),
                       (clinical, "COMET_ID"), (mapping, "Sample ID")]:
        if not frame[key].is_unique or frame[key].eq("").any():
            raise ValueError(f"Missing/duplicate source key: {key}")
    if not set(clinical.COMET_ID) <= set(comet["Sample ID"]):
        raise ValueError("Clinical samples lack COMET linkage")
    d = comet.merge(meta.add_prefix("meta_"), left_on="X850k Tumor File Name",
                    right_on="meta_Sentrix_ID", how="left", validate="many_to_one")
    d = d.merge(clinical.add_prefix("s4_"), left_on="Sample ID", right_on="s4_COMET_ID",
                how="left", validate="one_to_one").fillna("")
    d = d.merge(mapping.add_prefix("map_"), left_on="Sample ID", right_on="map_Sample ID",
                how="left", validate="one_to_one").fillna("")
    d = d[d["meta_Sample.Type"].eq("Patient tumor")].copy()
    d["patient_id"] = d["meta_UID.Subject"]
    if d.patient_id.eq("").any():
        raise ValueError("Unresolved patient identity")
    d["slide_id"] = d["Slide Scan File"].map(slide_id)
    other_slide = d["meta_Slide.Scan.File"].map(slide_id)
    d["identity_conflict"] = d["Comp Bio ID"].ne("") & d.meta_SJID.ne("") & d["Comp Bio ID"].ne(d.meta_SJID)
    d["slide_conflict"] = d.slide_id.ne("") & other_slide.ne("") & d.slide_id.ne(other_slide)
    d["slide_id"] = d.slide_id.where(d.slide_id.ne(""), other_slide)
    d["map_conflict"] = False
    for field in ["Comp Bio ID", "X850k Tumor File Name", "Slide Scan File", "Subtype"]:
        a, b = d[field].map(slide_id), d["map_" + field].map(slide_id)
        d["map_conflict"] |= a.ne("") & b.ne("") & a.ne(b)
    owners = d[d.slide_id.ne("")].groupby("slide_id").patient_id.nunique()
    d["slide_conflict"] |= d.slide_id.map(owners).fillna(0).gt(1)
    known_slides = {Path(f).stem for f in filenames}
    d["he_available"] = d.slide_id.isin(known_slides)
    d["cpg_available"] = d["meta_Final.QC"].eq("PASS") & d.meta_Sentrix_ID.ne("")
    d["s4_subtype_disagreement"] = d.s4_Subtype.ne("") & d.Subtype.ne(d.s4_Subtype)
    rows = []
    for uid, group in d.groupby("patient_id", sort=True):
        subtypes = set(group.Subtype) - {"", "Unknown"}
        risks = set(group.s4_Risk) - {""}
        subtype = next(iter(subtypes)) if len(subtypes) == 1 else ";".join(sorted(subtypes))
        risk = next(iter(risks)) if len(risks) == 1 else "Conflict" if risks else "Missing"
        role, reason = "excluded", "No eligible clinical High/Low label or subtype"
        if subtype == "ARMS" and risk == "Missing":
            role, reason = "target", "Unlabeled ARMS; predictions are not ground truth"
        elif subtype in {"ERMS", "Spindle"} and risk in {"High", "Low"}:
            role, reason = "train", "Observed clinical High/Low"
        flags = [field for field in ["identity_conflict", "slide_conflict", "map_conflict"] if group[field].any()]
        conflict = bool(flags)
        # Disagreement between the two source subtypes is recorded, but both are allowed.
        s4_types = set(group.s4_Subtype) - {""}
        if s4_types and (subtype == "ARMS" or not s4_types <= {"ERMS", "Spindle"}):
            conflict = True
            flags.append("s4_subtype_scope_conflict")
        if len(subtypes) != 1:
            flags.append("missing_or_conflicting_patient_subtype")
        if len(risks) > 1:
            flags.append("conflicting_patient_risk")
        if conflict or len(subtypes) != 1 or len(risks) > 1:
            role, reason = "excluded", "Identity, mapping, subtype scope or label conflict; review required"
        candidates = group[group.s4_Risk.eq(risk)] if role == "train" else group
        candidates = candidates.copy()
        candidates["treated"] = candidates["s4_Treatment"].eq("Y")
        candidates["not_diagnostic"] = candidates["s4_Diagnostic/Recurrent"].ne("D")
        candidates["sample_number"] = pd.to_numeric(candidates["Sample ID"].str.replace("RMS_", "", regex=False), errors="coerce")
        candidates = candidates.sort_values(["treated", "not_diagnostic", "sample_number", "Sample ID"])
        cpg = candidates[candidates.cpg_available]
        he = candidates[candidates.he_available]
        a = cpg.iloc[0] if len(cpg) else None
        b = he.iloc[0] if len(he) else None
        rows.append(dict(
            patient_id=uid, subtype=subtype, clinical_risk=risk, role=role, reason=reason,
            review_flags=";".join(flags),
            label=1 if role == "train" and risk == "High" else 0 if role == "train" else "",
            sample_ids=";".join(group["Sample ID"]), cpg_available=a is not None, he_available=b is not None,
            cpg_sample_id=a["Sample ID"] if a is not None else "",
            sentrix_id=a.meta_Sentrix_ID if a is not None else "",
            he_sample_id=b["Sample ID"] if b is not None else "", slide_id=b.slide_id if b is not None else "",
            cpg_treatment=a.s4_Treatment if a is not None else "",
            he_treatment=b.s4_Treatment if b is not None else "",
            cpg_presentation=a["s4_Diagnostic/Recurrent"] if a is not None else "",
            he_presentation=b["s4_Diagnostic/Recurrent"] if b is not None else "",
            source_subtype_disagreement=bool(group.s4_subtype_disagreement.any()),
        ))
    result = pd.DataFrame(rows)
    if not result.patient_id.is_unique:
        raise ValueError("Patient deduplication failed")
    return result


def prepare(workspace, output):
    root, out = Path(workspace), Path(output)
    out.mkdir(parents=True, exist_ok=False)
    paths = dict(comet=root / "COMET_RMS.xlsx", meta=root / "RMSs_meta.txt",
                 clinical=root / "COMET JCO Table S4 REV.xlsx", mapping=root / "COMET_RMS_map.csv",
                 inventory=root / "outputs/comet_risk_update_20261116/dnanexus_inventory.json")
    inv = json.loads(paths["inventory"].read_text())
    cohort = integrate(pd.read_excel(paths["comet"], keep_default_na=False),
        pd.read_csv(paths["meta"], sep="\t", keep_default_na=False),
        pd.read_excel(paths["clinical"], sheet_name="St Jude", header=2, keep_default_na=False),
        pd.read_csv(paths["mapping"], keep_default_na=False), inv["filenames"])
    cohort.to_csv(out / "cohort.csv", index=False)
    counts = cohort.groupby(["role", "subtype", "clinical_risk"], dropna=False).agg(
        patients=("patient_id", "size"), cpg=("cpg_available", "sum"), he=("he_available", "sum")).reset_index()
    counts.to_csv(out / "counts.csv", index=False)
    receipt = dict(endpoint="clinical_high_low", positive="High", negative="Low", intermediate="excluded",
        source_subtypes=["ERMS", "Spindle"], target_subtype="ARMS", target_truth_available=False,
        representative="Diagnostic and untreated preferred, then ascending COMET sample number; separate same-label samples per modality",
        image_inventory_date=inv["observed_date"], image_qc_verified=False,
        sources={key: dict(path=str(p), sha256=digest(p)) for key, p in paths.items()},
        cohort_sha256=digest(out / "cohort.csv"))
    meta = clean(pd.read_csv(paths["meta"], sep="\t", keep_default_na=False))
    comet = clean(pd.read_excel(paths["comet"], keep_default_na=False))
    unmapped = meta[meta["Sample.Type"].eq("Patient tumor") & ~meta.Sentrix_ID.isin(comet["X850k Tumor File Name"])]
    unmapped.to_csv(out / "unmapped_patient_metadata.csv", index=False)
    receipt["unmapped_patient_metadata_records"] = len(unmapped)
    (out / "cohort_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return counts
