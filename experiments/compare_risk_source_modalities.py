"""Evaluate CpG and H&E on identical labeled patients and CV assignments.

This auxiliary comparison does not replace either primary ARMS prediction run.
No ARMS rows enter these fits. Hyperparameters remain fixed, with no selection
using this comparison. Very few High patients make the estimates unstable.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from medgemma_fl.risk.features import load_cache, seal
from medgemma_fl.risk.model import fit


def compare_sources(cpg_cache, he_cache, output):
    inputs = {m: load_cache(p) for m, p in [('cpg', cpg_cache), ('he', he_cache)]}
    sources = {m: set(v[0].loc[v[0].role.eq('train'), 'patient_id']) for m, v in inputs.items()}
    ids = sorted(sources['cpg'] & sources['he'])
    if not ids:
        raise ValueError('No common labeled source patients')
    paired = {}
    for m, (rows, x, names, receipt) in inputs.items():
        if receipt['modality'] != m:
            raise ValueError('Cache modality mismatch')
        index = rows.reset_index().set_index('patient_id').loc[ids, 'index'].to_numpy()
        paired[m] = (rows.iloc[index].reset_index(drop=True), x[index], names, receipt)
    keys = ['patient_id', 'role', 'subtype', 'clinical_risk', 'label']
    pd.testing.assert_frame_equal(paired['cpg'][0][keys], paired['he'][0][keys])
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    cohort = out/'paired_source_cohort.csv'
    paired['cpg'][0].to_csv(cohort, index=False)
    results = {}
    for m, (rows, x, names, receipt) in paired.items():
        cache = out/(m+'_cache'); cache.mkdir()
        np.save(cache/'X.npy', x, allow_pickle=False)
        seal(cache, cohort, rows, names, m, dict(
            expected_train_patients=ids, expected_target_patients=[],
            parent_cache_receipt=receipt,
            restriction='Common observed ERMS/Spindle High/Low source patients only'))
        result = fit(cache, out/(m+'_run'), repeats=5, seed=20261129, top_k=1000, c=.1)
        results[m] = result['source_oof']
    a, b = [pd.read_csv(out/(m+'_run')/'source_oof_by_repeat.csv') for m in ['cpg', 'he']]
    pd.testing.assert_frame_equal(a[['patient_id','repeat','fold','clinical_risk']],
                                  b[['patient_id','repeat','fold','clinical_risk']])
    scores = a.merge(b, on=['patient_id','repeat','fold','clinical_risk'],
                     suffixes=('_cpg','_he'), validate='one_to_one')
    scores.to_csv(out/'paired_oof_by_repeat.csv', index=False)
    report = dict(n_common_source_patients=len(ids), identical_cv_assignments=True,
        source_oof=results, folds=min(4,results['he']['high'],results['he']['low']),
        repeats=5, seed=20261129, C=.1, cpg_top_k=1000,
        interpretation='Auxiliary fixed-cohort comparison; no ARMS validation and no statistical claim of superiority. Primary ARMS predictions remain unchanged.')
    (out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cpg-cache','he-cache','output']:
        p.add_argument('--'+name,required=True)
    print(json.dumps(compare_sources(**vars(p.parse_args())),indent=2))
