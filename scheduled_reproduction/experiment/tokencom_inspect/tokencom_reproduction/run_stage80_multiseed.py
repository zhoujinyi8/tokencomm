"""Complete all five stored trials at both SNRs with paired generation seeds.
Stage 79 is a strict subset. Copy its audited receipts once and run 240 new calls.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import run_stage79_multiseed as first
from run_stage79_multiseed import (ROOT, RUN, OFFICIAL, PHY, OLD, MODEL, sha, read, save, check)

PLAN=RUN/'stage80_plan.json'
OUT=RUN/'stage80_cases'
AUDIT=RUN/'stage79_token_audit.json'
ORIGINAL_PLAN='825216af80d8968e740435395cd9b31fa5e5567fe372cc778208e79e7056c47a'


def prepare():
    check(not PLAN.exists() and not OUT.exists(),'Study already exists')
    check(sha(first.PLAN)==ORIGINAL_PLAN,'stage79 plan')
    earlier=read(first.PLAN)
    check(earlier['runner_sha256']==sha(Path(first.__file__)),'import identity')
    for name,h in earlier['source_sha256'].items():
        check(sha(RUN/name)==h,name)
    audit=read(AUDIT)
    check(audit['all_checks_passed'] and len(audit['case_sha256'])==60,'stage79 audit')
    ledger=read(RUN/'stage62_matched_recovery_progress.json')
    previous={c['key']:c for c in earlier['cases']}
    with np.load(RUN/'stage26_official_demo_tokens.npz') as f:
        sent=f['tokens'].copy()
    cases=[]
    # Every trial included. Interleave SNRs and seeds within the same image.
    for t in [1,0,2,3,4]:
        for i in range(10):
            for seed in earlier['seeds']:
                for s,snr in [(0,6.),(4,8.)]:
                    stem=f'snr{s}_image{i:02d}_trial{t}'
                    key=stem+'_seed'+str(seed)
                    frame=OLD/(stem+'.json')
                    h=read(frame)
                    data=PHY/(stem+'.npz')
                    check(sha(frame)==ledger['case_sha256'][frame.name] and
                          h['lock_sha256']==earlier['source_sha256']['stage62_matched_recovery_lock.json'] and
                          sha(frame.with_suffix('.npz'))==h['latent_sha256'] and sha(data)==h['source_phy_sha256'],stem)
                    with np.load(data) as src:
                        check(np.array_equal(src['transmitted'].reshape(-1),sent[i].reshape(-1)) and
                              (src['snr_db'].item(),src['image_index'].item(),src['trial'].item())==(snr,i,t)
                              and src['source_image_sha256'].item()==h['source_sha256'] and src['crc_token_mask'].any(),stem)
                    c=dict(key=key,stem=stem,seed=seed,snr_db=snr,trial=t,image_index=i,
                           phy_sha256=h['source_phy_sha256'],reference_sha256=ledger['case_sha256'][frame.name],
                           reference_ids_sha256=h['latent_sha256'],image_sha256=h['source_sha256'])
                    if t==1:check(c==previous[key],key)
                    cases.append(c)
    check(len(cases)==len({c['key'] for c in cases})==300,'coverage')
    plan=dict(earlier,stage=80,created_utc=datetime.now(timezone.utc).isoformat(),trials=list(range(5)),
              cases=cases,expected_cases=300,shards=3,stage79_plan_sha256=ORIGINAL_PLAN,
              stage79_audit_sha256=sha(AUDIT),stage79_runner_sha256=earlier['runner_sha256'],
              runner_sha256=sha(Path(__file__)),new_generations=240,reused_from_stage79=60,
              protocol='All five stored physical trials per development image at 6 and 8 dB. Trial 1 reuses all audited stage79 token outputs, without recounting them. Fresh calls for the remaining four trials, including the historical positive control seed on each. Frozen CPU model, unmodified author token generation, fixed CRC masks, w=1 and provided class label. No holdout use.',
              analysis='Within each SNR compare direct against generated outputs, three seed pairs and both SNRs paired by image. Average across all seeds and trials within image first. Resample full images for uncertainty. Report all 300 generations but count only 100 distinct receptions and ten distinct images.',
              limits='Repeated analysis of ten previously observed development images. No new PHY, no retraining or gate selection. The three fixed seeds are not independent images. Noise draws between SNRs need not be identical. The class label cost is not modeled.')
    save(PLAN,plan)
    OUT.mkdir()
    import_audited()
    print('Prepared',len(cases),sha(PLAN))


def import_audited():
    plan=read(PLAN)
    check(sha(first.PLAN)==plan['stage79_plan_sha256'] and sha(AUDIT)==plan['stage79_audit_sha256'],'lineage')
    hashes=read(AUDIT)['case_sha256']
    for c in plan['cases']:
        if c['trial']!=1:continue
        k=c['key']
        old=first.OUT/(k+'.json')
        a=old.with_suffix('.npz')
        r=read(old)
        check(sha(old)==hashes[k] and r['array_sha256']==sha(a) and r['plan_sha256']==ORIGINAL_PLAN,k)
        dest=OUT/old.name
        b=dest.with_suffix('.npz')
        if not b.exists():
            with b.open('xb') as f:f.write(a.read_bytes())
        check(sha(b)==sha(a),k)
        rec=dict(r,origin='stage79',previous_receipt_sha256=hashes[k],plan_sha256=sha(PLAN))
        if not dest.exists():save(dest,rec)
        check(read(dest)==rec,k)


def run(shard):
    plan=read(PLAN)
    digest=sha(PLAN)
    check(plan['runner_sha256']==sha(Path(__file__)) and plan['stage79_runner_sha256']==sha(Path(first.__file__)),'script')
    check(sha(first.PLAN)==ORIGINAL_PLAN and sha(AUDIT)==plan['stage79_audit_sha256'],'parent')
    for k,v in plan['source_sha256'].items():
        check(sha(RUN/k)==v,k)
    for k,v in plan['author_source_sha256'].items():
        check(sha(OFFICIAL/k)==v,k)
    check(sha(MODEL)==plan['weights']['pretrained/official_tokcom/MaskGIT_ImageNet_256.pth'],'weight')
    import torch
    torch.set_num_threads(plan['threads'])
    sys.path.insert(0,str(OFFICIAL))
    from Network.transformer import MaskTransformer
    from Trainer.vit import MaskGIT
    from evaluate_stage9_pretrained_maskgit import IMAGENET_CLASS_IDS
    net=MaskTransformer(img_size=256,hidden_dim=768,codebook_size=1024,depth=24,heads=16,mlp_dim=3072,dropout=.1).eval()
    net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True,mmap=True)['model_state_dict'],strict=True,assign=True)
    traces=[]
    def record(ids):
        traces.append(ids.detach().clone())
        return traces[-1]
    harness=SimpleNamespace(vit=net,ae=SimpleNamespace(decode_code=record),patch_size=16,codebook_size=1024,args=SimpleNamespace(device='cpu'))
    harness.adap_sche=lambda step,mode:MaskGIT.adap_sche(harness,step,mode=mode)
    with np.load(RUN/'stage26_official_demo_tokens.npz') as f:
        meta=first.json.loads(f['metadata'].item())['rows']
    print('Ready',shard,torch.__version__,os.getpid(),flush=True)
    with torch.inference_mode():
        for c in plan['cases']:
            if c['trial']==1 or (c['image_index']+c['trial'])%3!=shard:continue
            key=c['key']
            target=OUT/(key+'.json')
            archive=target.with_suffix('.npz')
            if target.exists():
                r=read(target)
                check(r['plan_sha256']==digest and r['key']==key and r['array_sha256']==sha(archive),key)
                continue
            start=time.monotonic()
            source=PHY/(c['stem']+'.npz')
            check(sha(source)==c['phy_sha256'],key)
            with np.load(source) as f:
                tx=torch.from_numpy(f['transmitted'].copy()).long().reshape(1,16,16)
                rx=torch.from_numpy(f['received'].copy()).long().reshape_as(tx)
                mask=torch.from_numpy(f['crc_token_mask'].copy()).bool().reshape_as(tx)
            label=IMAGENET_CLASS_IDS[meta[c['image_index']]['class_name']]
            check(mask.any(),'planned masked input required')
            torch.manual_seed(c['seed'])
            np.random.seed(c['seed'])
            x=rx.clone()
            x[mask]=1024
            traces.clear()
            g=MaskGIT.GenDecoding(harness,init_code=x,_mask=mask.clone(),orig_code=tx.clone(),nb_sample=1,
                                  labels=torch.tensor([label]),w=1,**plan['generation_parameters'])
            y=traces[0].reshape_as(tx)
            check(len(traces)==3 and torch.equal(y[~mask],rx[~mask]) and torch.equal(traces[1],tx),key)
            a=rx!=tx
            b=y!=tx
            hits=int((~b&mask).sum())
            check(float(g[5])==hits/256 and int(g[6])==int(mask.sum()),'masked score')
            ids=y.numpy().reshape(-1).astype('<i4')
            prior=OLD/(c['stem']+'.npz')
            check(sha(prior)==c['reference_ids_sha256'],key)
            with np.load(prior) as f:
                diff=int(np.count_nonzero(ids!=f[plan['path']].reshape(-1)))
            if not archive.exists():
                tmp=archive.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,ids=ids)
                tmp.rename(archive)
            with np.load(archive) as f:check(np.array_equal(f['ids'],ids),'orphan array differs')
            row=dict(c,origin='fresh',plan_sha256=digest,ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),array_sha256=sha(archive),
                     masked=int(mask.sum()),before=int(a.sum()),after=int(b.sum()),repaired=int((a&~b).sum()),
                     spoiled=int((~a&b).sum()),masked_correct=hits,ter_af=float(g[5]),steps=len(g[4]),
                     unmasked_errors=int((~mask&b).sum()),changed_vs_historical=diff,torch_version=torch.__version__,
                     shard=shard,worker_pid=os.getpid(),elapsed_seconds=time.monotonic()-start)
            save(target,row)
            print(key,'changed',diff,'time',round(row['elapsed_seconds'],2),flush=True)
            if c['seed']==plan['seeds'][0]:check(diff==0,'reference mismatch')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--import-audited',action='store_true')
    mode.add_argument('--shard',type=int,choices=range(3))
    args=cli.parse_args()
    if args.prepare:prepare()
    elif args.import_audited:import_audited()
    else:run(args.shard)
