"""Re-decode the saved probe token IDs using a fresh VQGAN instance, no transformer."""
import hashlib
import json
import os
import sys

from stage76_tokcom_replay import RUN, ROOT, SRC, PLAN, FRESH, HISTORY, sha, array_hash, load, save, check


def main():
    plan = load(PLAN)
    report = load(RUN/'stage76_replay_summary.json')
    check(report['plan_sha256']==sha(PLAN),'plan')
    path = ROOT/'pretrained/official_tokcom/last.ckpt'
    check(sha(path)==plan['weights']['pretrained/official_tokcom/last.ckpt'],'VQGAN identity')
    check(all(sha(SRC/k)==h for k,h in plan['author_sha256'].items()),'source')
    import torch
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0,str(SRC))
    from Network.Taming.models.vqgan import VQModel

    torch.set_num_threads(4)
    vq = VQModel(**OmegaConf.load(SRC/'pretrained_maskgit/VQGAN/model.yaml').model.params).eval()
    params = torch.load(path,map_location='cpu',weights_only=True)['state_dict']
    check(not vq.load_state_dict(params,strict=False).missing_keys,'VQ model keys')
    del params
    with np.load(FRESH) as f:
        index = json.loads(f['metadata'].item())['selected_indices'][0]
    folder = ROOT/'data/imagenette_stage5'
    ref = torch.load(folder/'token_cache/val.pt',map_location='cpu',weights_only=True)['records'][index]
    image = folder/ref['image']
    check(sha(image)==ref['sha256']==load(HISTORY)['source_sha256'],'reference image')
    with Image.open(image) as f:
        target = transforms.ToTensor()(transforms.Resize((256,256))(f.convert('RGB')))[None]
    scores = []
    codes = RUN/'stage76_probe_ids.npz'
    with np.load(codes) as ids, torch.inference_mode():
        check(len(report['rows'])==len(ids.files)==3,'coverage')
        for row in report['rows']:
            name = row['name']
            seq = ids[name]
            check(seq.shape==(256,) and array_hash(seq)==row['generated_id_sha256'],'discrete IDs')
            x = vq.decode_code(torch.from_numpy(seq.copy()).long().reshape(1,16,16))
            pixels = x.numpy().astype('<f4',copy=False)
            check(pixels.shape==(1,3,256,256) and np.isfinite(pixels).all(),'image')
            digest = array_hash(pixels)
            mse = (x-target).square().mean().item()
            psnr = -10*np.log10(mse)
            scores.append(dict(condition=name,pixel_sha256=digest,pixel_exact=digest==row['pixel_sha256'],
                               psnr_db=psnr,psnr_abs_delta=abs(psnr-row['psnr_raw'])))
    same = all(s['pixel_exact'] and s['psnr_abs_delta']<1e-10 for s in scores)
    result = dict(stage=76,source_sha256=sha(ROOT/'verify_stage76_pixels.py'),report_sha256=sha(RUN/'stage76_replay_summary.json'),
                  ids_sha256=sha(codes),scores=scores,all_three_exact=same,
                  scope='Fresh CPU VQGAN from saved probe IDs. No transformer or channel rerun.')
    save(RUN/'stage76_pixel_verification.json',result)
    print('Fresh VQ decode',same,[s['psnr_abs_delta'] for s in scores])
    check(same,'fresh pixel reconstruction differs')


if __name__=='__main__':
    main()
