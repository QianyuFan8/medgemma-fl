"""Reproduce the original COMET EDA and overlay patient risk scores on fixed coordinates.

The original EDA is array-level and transductive. It is a visualization only;
its top-5% panel and coordinates must never enter source validation/training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def legacy():
    path = Path(__file__).with_name('umap_patient_tumor_subtype.py')
    spec = importlib.util.spec_from_file_location('original_comet_umap', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refit(data_dir, labels, risk, output):
    """Run the unchanged historical algorithm with explicit portable input paths."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    module = legacy()
    module.BETA_CANDIDATES = [Path(data_dir)]
    module.LABEL_CANDIDATES = [Path(labels)]
    module.load_risk = lambda: pd.read_excel(risk, sheet_name='St Jude', header=2)
    module.OUT_DIR = out
    module.main()
    files = dict(beta=Path(data_dir)/'RMSs_beta.txt', meta=Path(data_dir)/'RMSs_meta.txt',
                 labels=Path(labels), risk=Path(risk), original_code=Path(module.__file__))
    receipt = dict(method='Original COMET EDA; refitted from raw beta, no risk predictions used',
        unit='Array/sample, not unique patient', sample_type='Patient tumor', minimum_subtype_arrays=10,
        feature_selection='Top 5% variance after subtype-count filtering; 95% measurement coverage',
        preprocessing='Historical beta-only processing, median imputation, no scaling or detection-p mask',
        umap=dict(n_neighbors=15, min_dist=.1, metric='euclidean', random_state=42, n_components=2),
        n_features=len(pd.read_csv(out/'comet_patient_tumor_top5pct_cpgs.csv')),
        sources={k: dict(path=str(v), sha256=sha(v)) for k,v in files.items()},
        versions={p: importlib.metadata.version(p) for p in ['numpy','pandas','umap-learn','numba','scikit-learn']},
        limitation='A raw refit may differ from historical coordinates across software/platform versions; use saved coordinates to preserve a specific map.')
    (out/'reproduction_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def join_predictions(coordinates, metadata, cohort, predictions, modality="cpg"):
    """Keep every array and coordinate; propagate reviewed patient scores explicitly."""
    d, meta, c, pred = [x.copy() for x in (coordinates, metadata, cohort, predictions)]
    required = {'sample_id','sample_type','Subtype Use For Clustering','UMAP1','UMAP2','Risk'}
    if not required <= set(d.columns) or not d.sample_id.is_unique:
        raise ValueError('Expected unique original array coordinates and observed Risk')
    if not d.sample_type.eq('Patient tumor').all() or not np.isfinite(d[['UMAP1','UMAP2']]).all().all():
        raise ValueError('Invalid original patient-tumor coordinates')
    if not meta.Sentrix_ID.is_unique or not c.patient_id.is_unique or not pred.patient_id.is_unique:
        raise ValueError('Duplicate sample or patient join keys')
    if modality not in {'cpg', 'he'}:
        raise ValueError('Expected cpg or he modality')
    target = c[c.role.eq('target')]
    if not target.subtype.eq('ARMS').all() or not target.clinical_risk.eq('Missing').all():
        raise ValueError('Only reviewed unlabeled ARMS targets can receive predictions')
    if not set(pred.patient_id) <= set(target.patient_id) or not pred.subtype.eq('ARMS').all():
        raise ValueError('Predictions include an unreviewed or non-ARMS patient')
    if not pred.score_high.between(0,1).all() or not pred.predicted_risk.isin(['High','Low']).all():
        raise ValueError('Invalid prediction score or class')
    if not np.array_equal(pred.predicted_risk.eq('High'), pred.score_high.ge(.5)):
        raise ValueError('Prediction classes differ from the predeclared 0.5 threshold')
    d['Risk'] = d.Risk.fillna('').replace('Missing','')
    if not set(d.Risk) <= {'','High','Low','Int'}:
        raise ValueError('Unexpected observed clinical risk label')
    original_xy = d[['UMAP1','UMAP2']].to_numpy().copy()
    d = d.merge(meta[['Sentrix_ID','UID.Subject']].rename(columns={'UID.Subject':'patient_id'}),
                left_on='sample_id', right_on='Sentrix_ID', how='left', validate='one_to_one', sort=False)
    if d.patient_id.isna().any():
        raise ValueError('An original array has no patient mapping')
    input_key = 'sentrix_id' if modality == 'cpg' else 'he_sample_id'
    if modality == 'he' and ('Sample ID' not in d or input_key not in target):
        raise ValueError('H&E overlay requires original COMET Sample ID and reviewed he_sample_id')
    d = d.merge(target[['patient_id',input_key]].rename(columns={input_key:'prediction_input_array'}),
                on='patient_id', how='left', validate='many_to_one', sort=False)
    d = d.merge(pred[['patient_id','score_high','predicted_risk','fraction_fold_models_high']],
                on='patient_id', how='left', validate='many_to_one', sort=False)
    has = d.predicted_risk.notna()
    if (has & d['Subtype Use For Clustering'].ne('ARMS')).any() or (has & d.Risk.ne('')).any():
        raise ValueError('Prediction would overwrite observed risk or a non-ARMS array')
    if not np.array_equal(d[['UMAP1','UMAP2']].to_numpy(), original_xy):
        raise ValueError('Original coordinates or order changed')
    d['prediction_scope'] = np.where(~has, 'No prediction', np.where(d['sample_id' if modality == 'cpg' else 'Sample ID'].eq(d.prediction_input_array),
        'Scored representative array', 'Same-patient score propagated; array not separately scored'))
    d['display_risk'] = d.Risk.replace('', 'No risk label')
    d.loc[has,'display_risk'] = 'ARMS predicted ' + d.loc[has,'predicted_risk']
    visible = set(d.loc[has,'patient_id'])
    counts = d.groupby('display_risk').agg(arrays=('sample_id','size'), patients=('patient_id','nunique')).reset_index()
    d['prediction_modality'] = modality
    audit = dict(modality=modality, n_arrays=len(d), n_patients=d.patient_id.nunique(), coordinates_unchanged=True,
        predictions_total=len(pred), predicted_patients_visible=len(visible),
        prediction_patients_not_on_original_map=sorted(set(pred.patient_id)-visible),
        predicted_arrays=int(has.sum()), representative_arrays=int(d.prediction_scope.eq('Scored representative array').sum()),
        propagated_arrays=int(d.prediction_scope.str.startswith('Same-patient').sum()),
        original_arms_arrays=int(d['Subtype Use For Clustering'].eq('ARMS').sum()),
        unscored_arms_arrays=int((d['Subtype Use For Clustering'].eq('ARMS') & ~has).sum()),
        counts=counts.to_dict('records'),
        interpretation='Scores are patient-level predictions; repeated arrays are not independent predictions. Observed clinical labels remain unchanged.')
    return d, audit


def scatter_primary_subtypes(ax, xy, labels, title):
    """Group non-ERMS/ARMS labels for display without changing source metadata."""
    labels = labels.where(labels.isin(['ERMS', 'ARMS']), 'Other')
    legacy()._scatter(ax, xy, labels, ['Other', 'ERMS', 'ARMS'],
                      ['ERMS', 'ARMS', 'Other'],
                      {'ERMS': '#2ca02c', 'ARMS': '#1f77b4', 'Other': '#bdbdbd'}, title)


def plot_overlay(table, output, n_cpgs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m = legacy()
    xy = table[['UMAP1','UMAP2']].to_numpy()
    out = Path(output)
    fig, axes = plt.subplots(1,2,figsize=(16.4,6.3),layout='constrained',sharex=True,sharey=True)
    scatter_primary_subtypes(axes[0],xy,table[m.SUBTYPE_COL],f'Original subtype labels ({n_cpgs:,} selected features)')
    m.scatter_by_risk(axes[1],xy,table.Risk.replace('',np.nan),'Original observed clinical risk')
    fig.suptitle(f'COMET patient-tumor UMAP: original map ({len(table)} arrays; subtype n >= 10)')
    for ext in ['png','pdf']: fig.savefig(out/f'original_reference.{ext}',dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(16.4,7.2),layout='constrained',sharex=True,sharey=True)
    scatter_primary_subtypes(axes[0],xy,table[m.SUBTYPE_COL],'Original subtype labels')
    ax=axes[1]
    groups=['No risk label','Low','Int','High','ARMS predicted Low','ARMS predicted High']
    for label in groups:
        mask=table.display_risk.eq(label)
        if not mask.any(): continue
        predicted=label.startswith('ARMS predicted')
        risk=label.split()[-1] if predicted else label
        n=int(mask.sum());patients=table.loc[mask,'patient_id'].nunique()
        legend=f'{label} ({n} arrays / {patients} patients)' if predicted else f'{label} (n={n})'
        ax.scatter(*xy[mask].T,s=26 if predicted else 16,marker='^' if predicted else 'o',
                   color=m.RISK_COLORS[risk],alpha=.9,linewidths=.3 if predicted else 0,
                   edgecolors='#333333' if predicted else 'none',label=legend,zorder=4 if predicted else 2)
    ax.set(title='Observed risk + ARMS predicted risk',xlabel='UMAP 1',ylabel='UMAP 2')
    for panel in axes:
        handles, labels = panel.get_legend_handles_labels()
        panel.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=8,frameon=False)
        panel.set_title(panel.get_title(),pad=65)
    fig.suptitle('Same original UMAP coordinates; predictions change colors only',fontsize=14)
    fig.supxlabel('Circles: original labels. Triangles: patient predictions mapped to ARMS arrays (including repeated samples).\nARMS High/Low is unvalidated; UMAP separation is not evidence of prediction accuracy.',fontsize=10)
    for ext in ['png','pdf']: fig.savefig(out/f'risk_prediction_overlay.{ext}',dpi=200)
    plt.close(fig)


def overlay(coordinates, meta, cohort, predictions, output, cp_grid, modality='cpg'):
    out=Path(output)
    d,audit=join_predictions(pd.read_csv(coordinates),pd.read_csv(meta,sep='\t'),
                            pd.read_csv(cohort,keep_default_na=False),pd.read_csv(predictions),modality)
    n_cpgs=len(pd.read_csv(cp_grid,usecols=['cpg_id']))
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/'original_umap_with_predictions.csv',index=False)
    pd.DataFrame(audit['counts']).to_csv(out/'overlay_counts.csv',index=False)
    audit['sources']={key:dict(path=str(value),sha256=sha(value)) for key,value in
        dict(coordinates=coordinates,metadata=meta,cohort=cohort,predictions=predictions,selected_features=cp_grid).items()}
    audit['plot_code_sha256']=sha(__file__)
    audit['selected_features']=n_cpgs
    plot_overlay(d,out,n_cpgs)
    (out/'overlay_receipt.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('refit',help='Run the original beta-only EDA from raw data into a new directory')
    for arg in ['data-dir','labels','risk','output']: r.add_argument('--'+arg,required=True)
    r=sub.add_parser('overlay',help='Redraw and recolor supplied original coordinates; never refit')
    for arg in ['coordinates','meta','cohort','predictions','output','cp-grid']: r.add_argument('--'+arg,required=True)
    r.add_argument('--modality',choices=['cpg','he'],default='cpg')
    a=vars(p.parse_args());command=a.pop('command')
    print(json.dumps(refit(**a) if command=='refit' else overlay(**a),indent=2))


if __name__=='__main__': main()
