"""Matched receiver-CRC MaskGIT seed experiment. Run --prepare, then --shard 0 and --shard 1.
The author token generator is unmodified. Its three final image callbacks only collect IDs.
VQGAN inference and image metrics run separately in score_stage79.py.
"""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import argparse, hashlib, json, os, sys, time
import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs'
OFFICIAL=ROOT.parents[1]/'tokencom_official_reference'
PLAN=RUN/'stage79_plan.json'
OUT=RUN/'stage79_cases'
SEEDS=[20261124,20261125,20261126]
PHY=RUN/'stage61_matched_padded_inputs'
OLD=RUN/'stage62_matched_recovery'
MODEL=ROOT/'pretrained/official_tokcom/MaskGIT_ImageNet_256.pth'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def check(value,msg):
    if not value:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    check(not p.exists(),p)
    tmp.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+'\n').encode())
    tmp.rename(p)


def prepare():
    check(not PLAN.exists() and not OUT.exists(),'Existing study, use --shard to resume')
    locked={'stage62_matched_recovery_progress.json':'52a14f80a22f74b76a6fc8f6f618184177d2dc36b973d3f7f415687a4c9ce125',
            'stage62_matched_recovery_lock.json':'c3d7907e2e48eb0fa77d838e246c5b8e1b6863e74e8caad4fd9054a722d63230',
            'stage61_matched_padded_recovery_plan.json':'b7bf8a3c94c9a7fd7f0fe341ed69a6c09fd2f5cd19bb780b0759dd9fdafa24e9',
            'stage26_official_demo_tokens.npz':'cf1e038f146e2778afa4c66f75cc35e2369bab134ada6034e8462464c0ef64ca',
            'stage46_environment.json':'a67baad3cc0ebec20610b5823456c3ed7b46d75d078b9db191a02eb4ae446e10',
            'stage44_frozen_protocol.json':'e71782b05620880888cdf898cfeab3ceb2cca6878f88dc76f4afe9327c698cc1',
            'stage47_metrics_lock.json':'9cbde3826b7f4516919a1f8851f1a87d2bda3094dca8d49fdbf82424e02847fd'}
    for k,v in locked.items():
        check(sha(RUN/k)==v,k)
    base=read(RUN/'stage61_matched_padded_recovery_plan.json')
    ledger=read(RUN/'stage62_matched_recovery_progress.json')
    source=read(RUN/'stage46_environment.json')['author_source_sha256']
    for k,v in source.items():
        check(sha(OFFICIAL/k)==v,k)
    check(base['generation_seed']==SEEDS[0] and ledger['complete'],'reference')
    cases=[]
    with np.load(RUN/'stage26_official_demo_tokens.npz') as a:
        meta=json.loads(a['metadata'].item())['rows']
        sent=a['tokens'].copy()
    for i in range(10):
        for seed in SEEDS:
            for j in (0,4):
                snr=base['snr_db'][j]
                stem=f'snr{j}_image{i:02d}_trial1'
                phys=PHY/(stem+'.npz')
                history=OLD/(stem+'.json')
                ref=read(history)
                check(sha(history)==ledger['case_sha256'][history.name] and sha(phys)==ref['source_phy_sha256'],stem)
                check(sha(history.with_suffix('.npz'))==ref['latent_sha256'] and ref['lock_sha256']==locked['stage62_matched_recovery_lock.json'],stem)
                with np.load(phys) as p:
                    check(np.array_equal(p['transmitted'].reshape(-1),sent[i].reshape(-1))
                          and p['source_image_sha256'].item()==meta[i]['image_sha256']==ref['source_sha256']
                          and (p['snr_db'].item(),p['image_index'].item(),p['trial'].item())==(snr,i,1),stem)
                cases.append(dict(key=stem+'_seed'+str(seed),stem=stem,seed=seed,snr_db=snr,trial=1,image_index=i,
                                  phy_sha256=ref['source_phy_sha256'],reference_sha256=ledger['case_sha256'][history.name],
                                  reference_ids_sha256=ref['latent_sha256'],image_sha256=ref['source_sha256']))
    check(len(cases)==len(set(c['key'] for c in cases))==60,'design')
    save(PLAN,dict(stage=79,created_utc=datetime.now(timezone.utc).isoformat(),cases=cases,seeds=SEEDS,
                   snr_db=[6.,8.],images=10,trials=[1],expected_cases=60,threads=4,shards=2,
                   path='receiver_crc_with_cmi',class_mode=1,generation_parameters=base['generation_parameters'],
                   author_source_sha256=source,runner_sha256=sha(Path(__file__)),source_sha256=locked,
                   weights=read(RUN/'stage44_frozen_protocol.json')['weight_sha256'],
                   protocol='Full factorial on all ten stage5 development images. Trial index 1 is the second saved physical reception at each SNR, distinct from stage76 trial 0. Hold received IDs, CRC mask and supplied class fixed across the three generation seeds. Fresh inference for all cells, including seed 20261124 as a historical positive control. No holdout selection.',
                   analysis='Compare final ID mismatch, masked hits / 256, repairs, new errors, PSNR, LPIPS and CLIP against direct. Equal weights across three seeds within each image. Compare the two SNRs paired by image and seed. Report all three seed pairs including changes that retain correctness status. Do not count seeds as new independent images.',
                   limits='Single stored physical draw per image and SNR. Same image and trial index do not imply common noise between SNRs. Class supplied. No new PHY, training, tuning or paper-scale generalization.'))
    OUT.mkdir()
    print('Frozen',len(cases),'cases',sha(PLAN))


def run(shard):
    plan=read(PLAN)
    digest=sha(PLAN)
    check(plan['runner_sha256']==sha(Path(__file__)),'script identity')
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
        meta=json.loads(f['metadata'].item())['rows']
    print('Ready',shard,torch.__version__,os.getpid(),flush=True)
    with torch.inference_mode():
        for c in plan['cases']:
            if c['image_index']%2!=shard:continue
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
            row=dict(c,plan_sha256=digest,ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),array_sha256=sha(archive),
                     masked=int(mask.sum()),before=int(a.sum()),after=int(b.sum()),repaired=int((a&~b).sum()),
                     spoiled=int((~a&b).sum()),masked_correct=hits,ter_af=float(g[5]),steps=len(g[4]),
                     unmasked_errors=int((~mask&b).sum()),changed_vs_historical=diff,torch_version=torch.__version__,
                     shard=shard,worker_pid=os.getpid(),elapsed_seconds=time.monotonic()-start)
            save(target,row)
            print(key,'changed',diff,'time',round(row['elapsed_seconds'],2),flush=True)
            if c['seed']==SEEDS[0]:check(diff==0,'reference mismatch')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--shard',type=int,choices=(0,1))
    args=cli.parse_args()
    if args.prepare:prepare()
    else:run(args.shard)
