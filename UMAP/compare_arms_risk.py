"""Compare two prediction modalities on identical original coordinates (no UMAP fit)."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from explore_arms_risk import sha


def compare(cpg_overlay, he_overlay, output):
    c, h = [pd.read_csv(p, keep_default_na=False) for p in (cpg_overlay, he_overlay)]
    keys = ['sample_id', 'patient_id', 'UMAP1', 'UMAP2', 'Risk', 'Subtype Use For Clustering']
    pd.testing.assert_frame_equal(c[keys], h[keys], check_exact=True)
    if not c.sample_id.is_unique or not c.prediction_modality.eq('cpg').all() or not h.prediction_modality.eq('he').all():
        raise ValueError('Expected unique original arrays with CpG and H&E overlays')
    def patients(d):
        rows = d[d.predicted_risk.isin(['High','Low'])][['patient_id','score_high','predicted_risk']]
        if rows.groupby('patient_id').nunique().gt(1).any().any():
            raise ValueError('Conflicting repeated-array predictions')
        return rows.drop_duplicates('patient_id').set_index('patient_id')
    cp, hp = patients(c), patients(h)
    pairs = cp.join(hp, how='inner', lsuffix='_cpg', rsuffix='_he')
    if pairs.empty:
        raise ValueError('No common scored patients on the original map')
    pairs['agree'] = pairs.predicted_risk_cpg.eq(pairs.predicted_risk_he)
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(out/'common_patient_predictions.csv')
    pd.crosstab(pairs.predicted_risk_cpg, pairs.predicted_risk_he).reindex(
        index=['Low','High'], columns=['Low','High'], fill_value=0).to_csv(out/'prediction_agreement.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(18,6.4),layout='constrained',sharex=True,sharey=True)
    for ax,d,name in zip(axes[:2],[c,h],['CpG','H&E']):
        ax.scatter(d.UMAP1,d.UMAP2,color='#d0d0d0',s=14)
        for risk,color in [('Low','#2ca02c'),('High','#d62728')]:
            mask=d.predicted_risk.eq(risk)
            n=d.loc[mask,'patient_id'].nunique()
            ax.scatter(d.loc[mask,'UMAP1'],d.loc[mask,'UMAP2'],color=color,s=24,marker='^',
                       label=f'Predicted {risk}: {n} patients / {mask.sum()} arrays')
        ax.set_title(f'{name}: all available ARMS predictions')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=8)
    ax=axes[2];ax.scatter(c.UMAP1,c.UMAP2,color='#d0d0d0',s=14)
    categories = pairs.predicted_risk_cpg + ' / ' + pairs.predicted_risk_he
    for label,color in [('Low / Low','#2ca02c'),('High / High','#d62728'),
                        ('High / Low','#9467bd'),('Low / High','#ff7f0e')]:
        ids=categories[categories.eq(label)].index; mask=c.patient_id.isin(ids)
        if mask.any(): ax.scatter(c.loc[mask,'UMAP1'],c.loc[mask,'UMAP2'],s=24,color=color,marker='^',
                                  label=f'CpG / H&E {label}: {len(ids)} patients')
    ax.set_title(f'Common patients only (n={len(pairs)})')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=8)
    for ax in axes: ax.set(xlabel='UMAP 1',ylabel='UMAP 2')
    fig.suptitle('ARMS exploratory risk: same original UMAP coordinates')
    fig.supxlabel('Gray: no displayed prediction. Repeated arrays share a patient score. Agreement is not accuracy; ARMS has no risk ground truth.',fontsize=9)
    for ext in ['png','pdf']: fig.savefig(out/f'cpg_he_original_umap.{ext}',dpi=200)
    plt.close(fig)
    result=dict(common_patients_visible=len(pairs),agreement=float(pairs.agree.mean()),
        cpg_patients_visible=len(cp),he_patients_visible=len(hp),coordinates_unchanged=True,
        sources={str(p):sha(p) for p in (cpg_overlay,he_overlay)},
        limitation='Common patients on the original map only. Agreement is not clinical accuracy; source training cohorts differ.')
    (out/'comparison_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ['cpg-overlay','he-overlay','output']:p.add_argument('--'+a,required=True)
    print(json.dumps(compare(**vars(p.parse_args())),indent=2))
