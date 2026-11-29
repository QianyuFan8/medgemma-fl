"""Optional real UMAP smoke test; the risk CI job installs its plotting dependencies."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("umap") and importlib.util.find_spec("matplotlib"),
                     "Install requirements-risk.txt for UMAP checks")
class RiskPlotTests(unittest.TestCase):
    def test_real_source_fit_target_transform_exports(self):
        from medgemma_fl.risk.model import plot
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rng = np.random.default_rng(11)
            pd.DataFrame(dict(patient_id=[f"s{i}" for i in range(12)],
                              clinical_risk=["High"] * 4 + ["Low"] * 8)).to_csv(out / "source_oof_predictions.csv", index=False)
            pd.DataFrame(dict(patient_id=["a0", "a1", "a2"], score_high=[.1, .5, .9],
                              predicted_risk=["Low", "High", "High"])).to_csv(out / "arms_predictions.csv", index=False)
            np.savez(out / "visualization_features.npz", source=rng.normal(size=(12, 5)), target=rng.normal(size=(3, 5)))
            plot(out)
            xy = pd.read_csv(out / "umap_coordinates.csv")
            self.assertEqual(xy.role.value_counts().to_dict(), {"source": 12, "target": 3})
            self.assertTrue(np.isfinite(xy[["x", "y"]].to_numpy()).all())
            settings = json.loads((out / "umap_settings.json").read_text())
            self.assertFalse(settings["supervised"])
            self.assertEqual(settings["fit_population"], "source only")
            self.assertGreater((out / "risk_umap.pdf").stat().st_size, 1000)
            self.assertGreater((out / "risk_umap.png").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
