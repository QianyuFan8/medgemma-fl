"""Synthetic safeguards for the new endpoint and unlabeled transfer cohort."""
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd

from medgemma_fl.risk.cohort import integrate
from medgemma_fl.risk.features import cache_cpg, cache_he, load_cache, seal
from medgemma_fl.risk.model import CoverageVarianceSelector, fit, validate_roles


def sources():
    comet, meta, clinical = [], [], []
    for i, (subtype, risk) in enumerate([("ERMS", "High"), ("Spindle", "Low"),
                                       ("ARMS", ""), ("ARMS", ""), ("ERMS", "Int")]):
        sid, arr, subject = f"RMS_{i}", f"array{i}", f"p{i}"
        comet.append({"Sample ID": sid, "Subtype": subtype, "Comp Bio ID": subject + "_D",
                      "X850k Tumor File Name": arr, "Slide Scan File": "" if i in [2, 3] else str(100 + i)})
        meta.append({"Sentrix_ID": arr, "Sample.Type": "Patient tumor", "UID.Subject": subject,
                     "SJID": subject + "_D", "Final.QC": "PASS", "Slide.Scan.File": "NA" if i in [2, 3] else str(100 + i)})
        if risk:
            clinical.append({"COMET_ID": sid, "Subtype": subtype, "Risk": risk,
                             "binary risk": 0, "Diagnostic/Recurrent": "D", "Treatment": "N"})
    c = pd.DataFrame(comet)
    return c, pd.DataFrame(meta), pd.DataFrame(clinical), c.copy(), ["100.svs", "101.svs"]


def model_rows():
    rows = []
    for i in range(15):
        target, high = i >= 12, i < 4
        rows.append(dict(patient_id=f"p{i}", role="target" if target else "train",
                         subtype="ARMS" if target else "ERMS",
                         clinical_risk="Missing" if target else "High" if high else "Low",
                         label="" if target else 1 if high else 0))
    return pd.DataFrame(rows)


def synthetic_cache(root, target_scale=1):
    root.mkdir()
    rows = model_rows()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(len(rows), 9)).astype(np.float32)
    x[:4, 0] += 3
    x[12:] *= target_scale
    np.save(root / "X.npy", x)
    cohort = root / "cohort.csv"
    rows.to_csv(cohort, index=False)
    seal(root, cohort, rows, [f"cg{i}" for i in range(9)], "cpg",
         dict(expected_train_patients=rows.iloc[:12].patient_id.tolist(),
              expected_target_patients=rows.iloc[12:].patient_id.tolist()))
    return root


class RiskCohortTests(unittest.TestCase):
    def test_endpoint_and_missing_slides_are_not_conflated(self):
        out = integrate(*sources()).set_index("patient_id")
        self.assertEqual(out.loc["p0", "label"], 1)  # Clinical High even though binary risk is zero.
        self.assertEqual(out.loc["p4", "role"], "excluded")
        self.assertEqual(out.loc["p2", "role"], "target")
        self.assertEqual(out.loc["p3", "role"], "target")  # Two NA slides are not a shared slide.
        self.assertEqual(out.loc["p2", "label"], "")

    def test_patient_label_conflict_and_identity_conflict_are_excluded(self):
        c, m, s, mp, files = sources()
        m.loc[1, "UID.Subject"] = "p0"
        out = integrate(c, m, s, mp, files).set_index("patient_id")
        self.assertEqual(out.loc["p0", "role"], "excluded")
        c, m, s, mp, files = sources()
        m.loc[2, "SJID"] = "other_D"
        out = integrate(c, m, s, mp, files).set_index("patient_id")
        self.assertEqual(out.loc["p2", "role"], "excluded")

    def test_no_cross_sample_risk_transfer_for_image(self):
        c, m, s, mp, files = sources()
        c.loc[0, "Slide Scan File"] = ""
        m.loc[0, "Slide.Scan.File"] = ""
        mp = c.copy()
        extra_c = c.iloc[[0]].copy()
        extra_c["Sample ID"], extra_c["X850k Tumor File Name"], extra_c["Slide Scan File"] = "RMS_99", "array99", "199"
        extra_m = m.iloc[[0]].copy()
        extra_m["Sentrix_ID"], extra_m["Slide.Scan.File"] = "array99", "199"
        out = integrate(pd.concat([c, extra_c]), pd.concat([m, extra_m]), s,
                        pd.concat([mp, extra_c]), files + ["199.svs"]).set_index("patient_id")
        self.assertFalse(out.loc["p0", "he_available"])


class RiskFeatureTests(unittest.TestCase):
    def test_selection_is_fitted_to_source_and_rejects_changed_universe(self):
        x = np.array([[0, 0, np.nan], [1, 2, np.nan], [2, 4, np.nan], [3, 6, np.nan]], dtype=float)
        sel = CoverageVarianceSelector(top_k=1).fit(x)
        self.assertEqual(sel.indices_.tolist(), [1])
        self.assertEqual(sel.n_fit_samples_, 4)
        np.testing.assert_equal(sel.transform(np.array([[999, 8, 999]])), [[8]])
        with self.assertRaises(ValueError):
            sel.transform(np.ones((2, 4)))

    def test_raw_cache_keeps_full_probe_universe_and_checks_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = model_rows().iloc[[0, 4, 12]].copy()
            rows["sentrix_id"] = ["a", "b", "c"]
            rows["cpg_available"] = True
            rows.to_csv(root / "cohort.csv", index=False)
            raw = pd.DataFrame({"TargetID": [f"cg{i}" for i in range(10)]})
            for i, name in enumerate(["a", "b", "c"]):
                raw[name + ".Ave_Beta"] = np.linspace(.1, .8, 10) + .01 * i
                raw[name + ".Detection.Pval"] = .001
            raw.loc[0, "a.Detection.Pval"] = .5
            raw.to_csv(root / "beta.tsv", sep="\t", index=False)
            cache_cpg(root / "cohort.csv", root / "beta.tsv", root / "cache")
            _, x, names, _ = load_cache(root / "cache")
            self.assertEqual(x.shape, (3, 10))
            self.assertEqual(len(names), 10)
            self.assertTrue(np.isnan(x[0, 0]))
            bad = raw.drop(columns=["b.Detection.Pval"])
            bad.to_csv(root / "bad.tsv", sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "Detection-p"):
                cache_cpg(root / "cohort.csv", root / "bad.tsv", root / "bad_cache")

    def test_pooling_and_missing_source_assets(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = model_rows().iloc[[0, 4, 12]].copy()
            rows["he_available"] = True
            rows["he_sample_id"] = ["s1", "s2", "s3"]
            rows["slide_id"] = ["100", "101", "102"]
            rows.to_csv(root / "cohort.csv", index=False)
            bags = root / "bags"
            bags.mkdir()
            with h5py.File(bags / "100.h5", "w") as f:
                f.create_dataset("feats", data=[[1., 3.], [3., 5.]])
                f.attrs.update(model="hf-hub:bioptimus/H-optimus-1", norm="bioptimus")
            coverage = cache_he(root / "cohort.csv", [bags], root / "cache")
            _, x, _, _ = load_cache(root / "cache")
            np.testing.assert_allclose(x, [[2, 4]])
            self.assertEqual(coverage.available.sum(), 1)
            with self.assertRaisesRegex(ValueError, "Missing source features"):
                fit(root / "cache", root / "result")
            with h5py.File(bags / "101.h5", "w") as f:
                f.create_dataset("feats", data=[[5., 7.], [7., 9.]])
                f.attrs.update(model="hf-hub:bioptimus/H-optimus-1", norm="bioptimus")
            (bags / "100.h5").unlink()
            cache_he(root / "cohort.csv", [bags], root / "expanded", root / "cache")
            combined, xx, _, _ = load_cache(root / "expanded")
            self.assertEqual(len(combined), 2)
            np.testing.assert_allclose(xx, [[2, 4], [6, 8]])


class RiskModelTests(unittest.TestCase):
    def test_target_cannot_train_or_supply_ground_truth(self):
        rows = model_rows()
        rows.loc[12, "label"] = 1
        with self.assertRaisesRegex(ValueError, "ground-truth"):
            validate_roles(rows)
        rows = model_rows()
        rows.loc[0, "subtype"] = "ARMS"
        with self.assertRaisesRegex(ValueError, "Only ERMS"):
            validate_roles(rows)

    def test_source_model_and_oof_do_not_depend_on_target_features(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, scale in [("a", 1), ("b", 1000)]:
                cache = synthetic_cache(root / name, scale)
                result = fit(cache, root / (name + "_fit"), repeats=2, top_k=5)
                self.assertIsNone(result["arms_performance"])
                self.assertEqual(result["source_oof"]["n_patients"], 12)
                self.assertEqual(result["arms_scored"], 3)
            a = joblib.load(root / "a_fit/model.joblib")
            b = joblib.load(root / "b_fit/model.joblib")
            np.testing.assert_allclose(a.named_steps["classifier"].coef_, b.named_steps["classifier"].coef_)
            sa = pd.read_csv(root / "a_fit/source_oof_predictions.csv")
            sb = pd.read_csv(root / "b_fit/source_oof_predictions.csv")
            pd.testing.assert_frame_equal(sa, sb)
            folds = pd.read_csv(root / "a_fit/source_oof_by_repeat.csv")
            self.assertEqual(folds.groupby("patient_id").size().unique().tolist(), [2])

    def test_tampered_cache_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            cache = synthetic_cache(Path(td) / "cache")
            (cache / "feature_ids.json").write_text('["wrong"]')
            with self.assertRaisesRegex(ValueError, "Changed cached input"):
                load_cache(cache)


if __name__ == "__main__":
    unittest.main()
