"""Cohort priority, modality identity and fixed-coordinate comparison invariants."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'UMAP'))
from explore_arms_risk import join_predictions
from compare_arms_risk import compare
spec=importlib.util.spec_from_file_location('he_encoder',ROOT/'experiments/encode_risk_he.py')
encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)


class HEWorkflowTests(unittest.TestCase):
    def test_source_first_and_skip_available(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'coverage.csv'
            pd.DataFrame(dict(patient_id=['t','s1','s2','s3'],slide_id=['1','2','3','4'],
                role=['target','train','train','train'],clinical_risk=['Missing','Low','High','High'],
                available=[False,False,False,True])).to_csv(p,index=False)
            self.assertEqual(encoder.planned_slides(p).slide_id.tolist(),['3','2','1'])
            f=pd.read_csv(p,dtype={"slide_id":str});f.loc[0,'slide_id']='../escape';f.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'Invalid slide'):encoder.planned_slides(p)

    def inputs(self):
        coords=pd.DataFrame(dict(sample_id=['a','b','c'],sample_type='Patient tumor',
            **{'Subtype Use For Clustering':['ARMS']*3,'Sample ID':['RMS_1','RMS_2','RMS_3']},
            UMAP1=[1.,2.,3.],UMAP2=[4.,5.,6.],Risk=['','','']))
        meta=pd.DataFrame({'Sentrix_ID':['a','b','c'],'UID.Subject':['p','p','q']})
        cohort=pd.DataFrame(dict(patient_id=['p','q'],role='target',subtype='ARMS',clinical_risk='Missing',
            sentrix_id=['a','c'],he_sample_id=['RMS_2','RMS_3']))
        pred=pd.DataFrame(dict(patient_id=['p','q'],subtype='ARMS',score_high=[.8,.2],
            predicted_risk=['High','Low'],fraction_fold_models_high=[.6,0.]))
        return coords,meta,cohort,pred

    def test_he_representative_is_he_sample_not_cpg_array(self):
        d,a=join_predictions(*self.inputs(),modality='he')
        self.assertTrue(d.iloc[0].prediction_scope.startswith('Same-patient'))
        self.assertEqual(d.iloc[1].prediction_scope,'Scored representative array')
        self.assertEqual(a['representative_arrays'],2)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Plotting is covered by the risk CI environment")
    def test_comparison_counts_patients_and_rejects_shifted_coordinates(self):
        args=self.inputs();c,_=join_predictions(*args)
        args[3].loc[0,['score_high','predicted_risk']]=[.1,'Low']
        h,_=join_predictions(*args,modality='he')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cp=root/'c.csv';hp=root/'h.csv'
            c.to_csv(cp,index=False);h.to_csv(hp,index=False)
            report=compare(cp,hp,root/'out')
            self.assertEqual(report['common_patients_visible'],2)
            self.assertEqual(report['agreement'],.5)
            h.loc[0,'UMAP1']+=1;h.to_csv(hp,index=False)
            with self.assertRaises(AssertionError):compare(cp,hp,root/'bad')


if __name__=='__main__':unittest.main()
