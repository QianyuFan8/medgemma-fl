"""Checks for array-level overlays of reviewed patient predictions."""
import importlib.util
from pathlib import Path
import unittest
import pandas as pd
import numpy as np

spec=importlib.util.spec_from_file_location('original_overlay',Path(__file__).resolve().parents[1]/'UMAP/explore_arms_risk.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class OriginalOverlayTests(unittest.TestCase):
    def inputs(self):
        coords=pd.DataFrame(dict(sample_id=['a','b','c','d'],sample_type='Patient tumor',
            **{'Subtype Use For Clustering':['ERMS','ARMS','ARMS','ARMS']},
            UMAP1=[3.,1.,9.,7.],UMAP2=[4.,5.,2.,8.],Risk=['Int',None,None,None]))
        meta=pd.DataFrame({'Sentrix_ID':['a','b','c','d'],'UID.Subject':['source','target','target','excluded']})
        cohort=pd.DataFrame(dict(patient_id=['source','target','excluded','absent'],role=['excluded','target','excluded','target'],
            subtype=['ERMS','ARMS','ARMS','ARMS'],clinical_risk=['Int','Missing','Missing','Missing'],sentrix_id=['a','b','d','e']))
        pred=pd.DataFrame(dict(patient_id=['target','absent'],subtype='ARMS',score_high=[.8,.2],
            predicted_risk=['High','Low'],fraction_fold_models_high=[.6,0.]))
        return coords,meta,cohort,pred

    def test_repeated_arrays_keep_coordinates_and_scope(self):
        args=self.inputs();d,a=m.join_predictions(*args)
        np.testing.assert_array_equal(d[['UMAP1','UMAP2']],args[0][['UMAP1','UMAP2']])
        self.assertEqual(d.sample_id.tolist(),['a','b','c','d'])
        self.assertEqual(d.display_risk.tolist(),['Int','ARMS predicted High','ARMS predicted High','No risk label'])
        self.assertEqual(a['predicted_patients_visible'],1)
        self.assertEqual(a['predicted_arrays'],2)
        self.assertEqual(a['representative_arrays'],1)
        self.assertEqual(a['propagated_arrays'],1)
        self.assertEqual(a['prediction_patients_not_on_original_map'],['absent'])
        self.assertEqual(a['unscored_arms_arrays'],1)

    def test_rejects_duplicate_patient_predictions(self):
        args=list(self.inputs());args[3]=pd.concat([args[3],args[3].iloc[:1]])
        with self.assertRaisesRegex(ValueError,'Duplicate'):m.join_predictions(*args)

    def test_rejects_overwriting_observed_risk(self):
        args=list(self.inputs());args[0].loc[1,'Risk']='Low'
        with self.assertRaisesRegex(ValueError,'overwrite'):m.join_predictions(*args)

    def test_rejects_unreviewed_predictions_and_wrong_threshold(self):
        args=list(self.inputs());args[3].loc[0,'patient_id']='excluded'
        with self.assertRaisesRegex(ValueError,'unreviewed'):m.join_predictions(*args)
        args=list(self.inputs());args[3].loc[0,'predicted_risk']='Low'
        with self.assertRaisesRegex(ValueError,'threshold'):m.join_predictions(*args)


if __name__=='__main__':unittest.main()
