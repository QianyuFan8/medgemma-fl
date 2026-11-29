"""Resume frozen H-Optimus-1 encoding, source first, one private WSI at a time.

Run in a private Colab GPU runtime. The optional signed-link manifest is private;
URLs are never logged or copied into receipts. Downloaded temporary WSI files are
removed only after successful atomic feature writing. Existing bags must validate.
"""
import argparse
import importlib.util
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def planned_slides(coverage):
    c = pd.read_csv(coverage, dtype={'slide_id':str})
    if not c.patient_id.is_unique or not c.slide_id.is_unique:
        raise ValueError('Expected one reviewed patient and slide per row')
    if not c.slide_id.str.fullmatch(r'[0-9]+').all() or not c.role.isin(['train','target']).all():
        raise ValueError('Invalid slide identifier or role')
    if not c.available.isin([True,False]).all():
        raise ValueError('Invalid availability flags')
    c = c[~c.available].copy()
    c['priority'] = c.role.map({'train':0,'target':1})
    return c.sort_values(['priority','clinical_risk','patient_id'])


def valid_bag(path, slide_id):
    import h5py
    with h5py.File(path,'r') as b:
        if (b.attrs.get('model') != 'hf-hub:bioptimus/H-optimus-1' or
            b.attrs.get('norm') != 'bioptimus' or b.attrs.get('tile') != 224 or
            b.attrs.get('target_mpp') != .5 or b.attrs.get('risk_recipe') != 'frozen-4000-seed20261011-v1' or
            Path(str(b.attrs.get('slide',''))).stem != str(slide_id)):
            raise ValueError('Existing bag identity/recipe mismatch')
        x=b['feats'][:]
        if x.ndim!=2 or x.shape[1]!=1536 or not 0<len(x)<=4000 or not np.isfinite(x).all():
            raise ValueError('Invalid feature dimensions or values')
        if b['coords'].shape != (len(x),2): raise ValueError('Invalid tile coordinates')
        return len(x)


def encode(coverage, output, slide_dir=None, links=None, limit=1, max_minutes=30,
           batch_size=4, num_workers=0):
    if limit<1 or max_minutes<=0: raise ValueError('Specify a positive batch and time limit')
    if batch_size < 1 or num_workers < 0:
        raise ValueError('batch_size must be positive and num_workers nonnegative')
    import h5py
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU runtime for frozen extraction')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    plan=planned_slides(coverage)
    todo=[]
    for row in plan.itertuples():
        bag=out/f'{row.slide_id}.h5'
        if bag.exists(): valid_bag(bag,row.slide_id)
        else: todo.append(row)
    todo=todo[:limit]
    if not todo: print('Selected missing slides already encoded');return
    cloud={r['name']:r for r in json.loads(Path(links).read_text())['files']} if links else {}
    for row in todo:
        name=f'{row.slide_id}.svs'
        local=Path(slide_dir)/name if slide_dir else None
        if not (local and local.is_file()) and name not in cloud:
            raise FileNotFoundError(f'{name}: supply local WSI or private signed links before starting GPU encoding')
    spec=importlib.util.spec_from_file_location('risk_encoder',Path(__file__).resolve().parents[1]/'data_preprocessing/wsi_embed.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    started=time.monotonic()
    model,transform,dim=mod.load_encoder('hf-hub:bioptimus/H-optimus-1',torch.device('cuda'),'bioptimus')
    if dim!=1536: raise ValueError('Encoder dimension differs from cached H-Optimus-1')
    args=SimpleNamespace(assume_mpp=None,tile=224,target_mpp=.5,coords_dir=None,
        sat_thresh=8,tissue_frac=.5,max_tiles=4000,seed=20261011,batch_size=batch_size,num_workers=num_workers,
        progress_every=500,
        model='hf-hub:bioptimus/H-optimus-1',norm='bioptimus')
    for row in todo:
        if (time.monotonic()-started)/60>=max_minutes:
            print('Time budget reached between slides; rerun to resume');break
        print(f'Start {row.slide_id} ({row.role})',flush=True)
        name=f'{row.slide_id}.svs'; local=Path(slide_dir)/name if slide_dir else None
        owned=False; t=time.monotonic()
        if not (local and local.is_file()):
            import requests
            entry=cloud[name]
            if not entry['url'].startswith('https://'): raise ValueError('HTTPS download required')
            scratch=out/'temporary_wsi';scratch.mkdir(exist_ok=True)
            if shutil.disk_usage(scratch).free<entry['size']+5*2**30: raise OSError('Insufficient temporary disk space')
            local=scratch/name
            # Only this run owns this scratch path; never remove a supplied local WSI.
            try:
                with requests.get(entry['url'],headers=entry.get('headers',{}),stream=True,timeout=(30,120)) as r:
                    if r.status_code!=200: raise RuntimeError('WSI download failed; refresh private signed links')
                    with local.open('wb') as f:
                        for block in r.iter_content(4*1024*1024): f.write(block)
            except requests.RequestException:
                raise RuntimeError('WSI download interrupted; retry or refresh private links') from None
            if local.stat().st_size!=entry['size']: raise ValueError('WSI byte count mismatch')
            owned=True
        from medgemma_fl.risk.cohort import digest
        image_sha=digest(local)
        download_seconds=time.monotonic()-t;t_encode=time.monotonic()
        print(f'{row.slide_id}: WSI verified; extracting features',flush=True)
        partial=out/f'{row.slide_id}.partial.h5'; final=out/f'{row.slide_id}.h5'
        n,_,_=mod.embed_slide(local,partial,model,transform,dim,args,torch.device('cuda'))
        with h5py.File(partial,'a') as b:
            b.attrs.update(risk_recipe='frozen-4000-seed20261011-v1',image_sha256=image_sha,
                           seed=args.seed,max_tiles=args.max_tiles)
        valid_bag(partial,row.slide_id)
        partial.replace(final)
        receipt=dict(slide_id=row.slide_id,tiles=n,role=row.role,image_sha256=image_sha,
            bag_sha256=digest(final),download_and_hash_seconds=download_seconds,
            encode_seconds=time.monotonic()-t_encode,gpu=torch.cuda.get_device_name(),
            recipe=vars(args),torch_version=torch.__version__)
        (out/f'{row.slide_id}.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        if owned: local.unlink()
        print(f'{row.slide_id}: {n} tiles; {receipt["encode_seconds"]:.1f} seconds encoding',flush=True)
    print('Batch finished. Check Colab compute units, save bags, then disconnect GPU when done.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['coverage','output']:p.add_argument('--'+name,required=True)
    for name in ['slide-dir','links']:p.add_argument('--'+name)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--max-minutes',type=float,default=30)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--num-workers',type=int,default=0)
    encode(**vars(p.parse_args()))
