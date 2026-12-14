"""Re-encode ten development images and probe the role of orig_code in GenDecoding.

The first 6 dB receiver-CRC example is chosen by saved index, before this replay.
The shifted-reference arm changes the scoring reference, not the received input.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
SRC = ROOT.parents[1]/'tokencom_official_reference'
KEY = 'snr0_image00_trial0'
PLAN = RUN/'stage76_replay_plan.json'
SOURCE = RUN/'stage61_matched_padded_inputs'/(KEY+'.npz')
HISTORY = RUN/'stage62_matched_recovery'/(KEY+'.json')
CODES = HISTORY.with_suffix('.npz')
FRESH = RUN/'stage76_restored_vq_tokens.npz'
OLD = RUN/'stage26_official_demo_tokens.npz'
PARAMS = RUN/'stage61_matched_padded_recovery_plan.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(path,item):
    with path.open('x',encoding='utf8') as f:
        json.dump(item,f,allow_nan=False,indent=2)


def check(value,reason):
    if not value:
        raise ValueError(reason)


def array_hash(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def prepare():
    p = load(PARAMS)
    h = load(HISTORY)
    lock = RUN/'stage62_matched_recovery_lock.json'
    ledger = load(RUN/'stage62_matched_recovery_progress.json')
    check(sha(HISTORY)==ledger['case_sha256'][HISTORY.name] and sha(CODES)==h['latent_sha256'],'old codes')
    check(sha(SOURCE)==h['source_phy_sha256'] and sha(lock)==h['lock_sha256'] and
          sha(PARAMS)==load(lock)['plan_sha256'],'locked reception')
    protocol = RUN/'stage44_frozen_protocol.json'
    check(sha(protocol)=='e71782b05620880888cdf898cfeab3ceb2cca6878f88dc76f4afe9327c698cc1','protocol')
    source = load(RUN/'stage46_environment.json')['author_source_sha256']
    check(all(sha(SRC/name)==digest for name,digest in source.items()),'author code')
    with np.load(OLD) as old, np.load(FRESH) as fresh:
        a,b = old['tokens'],fresh['tokens']
        check(a.shape==b.shape==(10,256) and a.dtype==b.dtype,'shape or dtype')
        check(np.array_equal(a,b) and json.loads(old['metadata'].item())==json.loads(fresh['metadata'].item()),'encoder outputs')
        token_hash = array_hash(b)
    seed = p['generation_seed']
    result = dict(stage=76,scope='Single development reception, 6 dB, CRC mask with supplied class label. No new channel transmission.',
                  key=KEY,author_sha256=source,weights=load(protocol)['weight_sha256'],runner_sha256=sha(Path(__file__)),
                  input_hashes={str(p.relative_to(RUN).as_posix()):sha(p) for p in [OLD,FRESH,HISTORY,CODES,SOURCE,PARAMS]},
                  encoder_sha256=sha(ROOT/'cache_stage26_official_tokens.py'),encoder_images=10,
                  matching_ids=2560,token_array_sha256=token_hash,source_and_metadata_equal=True,
                  conditions=[dict(name='original',offset=0,seed=seed),dict(name='shifted_reference',offset=1,seed=seed),
                              dict(name='next_seed',offset=0,seed=seed+1)],
                  intervention='Add one modulo 1024 to all orig_code positions in the shifted arm. Keep receiver CRC mask, class, init_code and seed fixed. Score every arm against the actual transmitted IDs as well as its own supplied reference.',
                  endpoints='Check exact output IDs against the historical arm, compare generated pixel hashes and returned TER_af. Seed sensitivity is descriptive for one input only.')
    save(PLAN,result)
    print('Matched all 2560 IDs, plan saved',flush=True)


def replay():
    start = time.monotonic()
    plan = load(PLAN)
    check(sha(Path(__file__))==plan['runner_sha256'],'runner')
    for folder,group in [(RUN,'input_hashes'),(SRC,'author_sha256'),(ROOT,'weights')]:
        for name,expected in plan[group].items():
            check(sha(folder/name)==expected,name)
    print('All sources and pretrained weights verified',flush=True)
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0,str(SRC))
    from Network.Taming.models.vqgan import VQModel
    from Network.transformer import MaskTransformer
    from Trainer.vit import MaskGIT
    from evaluate_stage9_pretrained_maskgit import IMAGENET_CLASS_IDS
    torch.set_num_threads(4)
    vq = VQModel(**OmegaConf.load(SRC/'pretrained_maskgit/VQGAN/model.yaml').model.params).eval()
    state = torch.load(ROOT/'pretrained/official_tokcom/last.ckpt',map_location='cpu',weights_only=True)
    check(not vq.load_state_dict(state['state_dict'],strict=False).missing_keys,'missing VQ weights')
    del state
    model = MaskTransformer(img_size=256,hidden_dim=768,codebook_size=1024,depth=24,heads=16,mlp_dim=3072,dropout=.1).eval()
    path = ROOT/'pretrained/official_tokcom/MaskGIT_ImageNet_256.pth'
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True,mmap=True)['model_state_dict'],
                          strict=True,assign=True)
    wrapper = SimpleNamespace(vit=model,ae=vq,patch_size=16,codebook_size=1024,args=SimpleNamespace(device='cpu'))
    wrapper.adap_sche = lambda step,mode:MaskGIT.adap_sche(wrapper,step,mode=mode)
    with np.load(FRESH) as v:
        meta = json.loads(v['metadata'].item())
        tx = torch.from_numpy(v['tokens'][0].copy()).long().reshape(1,16,16)
    with np.load(SOURCE) as v:
        rx = torch.from_numpy(v['received'].copy()).long().reshape_as(tx)
        mask = torch.from_numpy(v['crc_token_mask'].copy()).bool().reshape_as(tx)
        check(np.array_equal(v['transmitted'].reshape(-1),tx.numpy().reshape(-1)),'transmitted IDs')
    with np.load(CODES) as v:
        historical = v['receiver_crc_with_cmi'].reshape(-1).copy()
    reference_row = next(x for x in load(HISTORY)['rows'] if x['path']=='receiver_crc_with_cmi')
    label = IMAGENET_CLASS_IDS[meta['rows'][0]['class_name']]
    data = ROOT/'data/imagenette_stage5'
    cache = torch.load(data/'token_cache/val.pt',map_location='cpu',weights_only=True)
    src = data/cache['records'][meta['selected_indices'][0]]['image']
    check(sha(src)==meta['rows'][0]['image_sha256']==load(HISTORY)['source_sha256'],'source image')
    transform = transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()])
    with Image.open(src) as image:
        original = transform(image.convert('RGB'))[None]
    del cache
    captured = []
    decode = vq.decode_code
    def capture(codes):
        captured.append(codes.detach().clone())
        return decode(codes)
    vq.decode_code = capture
    results = []
    arrays = {}
    print('Ready',round(time.monotonic()-start,1),flush=True)
    with torch.inference_mode():
        for cond in plan['conditions']:
            name = cond['name']
            ref = (tx+cond['offset'])%1024
            torch.manual_seed(cond['seed'])
            np.random.seed(cond['seed'])
            initial = rx.clone()
            initial[mask] = 1024
            captured.clear()
            g = MaskGIT.GenDecoding(wrapper,init_code=initial,_mask=mask.clone(),orig_code=ref.clone(),
                nb_sample=1,labels=torch.tensor([label]),w=1,**load(PARAMS)['generation_parameters'])
            final = captured[0].reshape_as(tx)
            check(torch.equal(final[~mask],rx[~mask]),'edited unmasked position')
            check(torch.equal(captured[1].reshape_as(ref),ref),'reference intervention')
            hits = int((final[mask]==ref[mask]).sum())
            check(abs(float(g[5])-hits/256)<1e-8 and int(g[6])==int(mask.sum()),'TER_af definition')
            arr = final.numpy().reshape(-1).astype('<i4')
            pixels = g[0].numpy().astype('<f4',copy=False)
            check(pixels.shape==(1,3,256,256) and np.isfinite(pixels).all(),'invalid image')
            psnr = float(-10*np.log10(float((g[0]-original).square().mean())))
            row = dict(**cond,reference_ter_af=float(g[5]),masked_positions=int(mask.sum()),
                       correct_masked_against_supplied_reference=hits,
                       correct_masked_against_true_ids=int((final[mask]==tx[mask]).sum()),
                       residual_wrong_against_true_ids=int((final!=tx).sum()),psnr_raw=psnr,
                       generated_id_sha256=array_hash(arr),pixel_sha256=array_hash(pixels),
                       changed_ids_vs_historical=int(np.count_nonzero(arr!=historical)),steps=len(g[4]))
            arrays[name]=arr
            results.append(row)
            save(RUN/('stage76_case_'+name+'.json'),row)
            print(name,row['changed_ids_vs_historical'],psnr,round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(RUN/'stage76_probe_ids.npz',**arrays)
    first,shifted,fresh = results
    report = dict(stage=76,plan_sha256=sha(PLAN),encoder_matching_ids=plan['matching_ids'],
                  both_pretrained_hashes_exact=True,author_sources_exact=True,
                  historical_generated_ids_exact=first['changed_ids_vs_historical']==0,
                  historical_psnr_delta=first['psnr_raw']-reference_row['psnr_raw'],
                  shifted_reference_same_ids=first['generated_id_sha256']==shifted['generated_id_sha256'],
                  shifted_reference_same_pixels=first['pixel_sha256']==shifted['pixel_sha256'],
                  shifted_reference_changed_reported_statistic=first['reference_ter_af']!=shifted['reference_ter_af'],
                  seed_changed_ids=int((arrays['original']!=arrays['next_seed']).sum()),
                  rows=results,scope=plan['scope'],single_example_only=True,original_mask_is_crc=True,
                  class_side_information_supplied=True,full_paper_reproduction_complete=False)
    save(RUN/'stage76_replay_summary.json',report)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--prepare',action='store_true')
    if cli.parse_args().prepare:
        prepare()
    else:
        replay()
