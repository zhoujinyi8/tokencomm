"""Perceptual metrics from saved receiver pixels, with erasures explicitly left without images."""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import clip,lpips
from cheng_endpoint_policy import summarize_group
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_endpoint_plan.json');progress=read('stage67_native_progress.json');assert progress['complete'] and progress['plan_sha256']==sha(run/'stage67_endpoint_plan.json')
for n,h in plan['source_sha256'].items():assert sha(r/n)==h
metric=read('stage47_metrics_lock.json');assert sha(run/'stage47_metrics_lock.json')==plan['metric_lock_sha256']
assert sha(Path.home()/'.cache/clip/ViT-B-32.pt')==metric['clip_weight_sha256']
assert sha(Path(lpips.__file__).parent/'weights/v0.1/alex.pth')==metric['lpips_linear_sha256']
assert sha(Path.home()/'.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth')==metric['alexnet_sha256']
references={v['image_index']:v for v in read('stage66_perceptual.json')['cases'] if v['arm_id']==plan['selected_arm_id']};assert len(references)==10
torch.set_num_threads(plan['metric_threads']);perceptual=lpips.LPIPS(net='alex').eval();clip_model,clip_preprocess=clip.load('ViT-B/32',device='cpu');clip_model.eval()
transform=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()]);to_pil=transforms.ToPILImage();target=run/'stage67_endpoint_cases';target.mkdir(exist_ok=True)
for case in plan['cases']:
    index=case['case_index'];path=target/f'case{index:03d}.json';ref=references[case['image_index']]
    if path.exists():
        v=json.loads(path.read_text(encoding='utf-8'));assert v['plan_sha256']==sha(run/'stage67_endpoint_plan.json');continue
    row=dict(case_index=index,image_index=case['image_index'],trial=case['trial'],snr_db=case['snr_db'],plan_sha256=sha(run/'stage67_endpoint_plan.json'),received_sha256=case['received_sha256'],metrics=None,new_native_decoder_forwards=0)
    if case['byte_exact']:
        row.update(outcome='clean_reference',metrics={k:ref[k] for k in ('psnr_decoded','lpips_normalized','clip_clipped')},reference_pixel_sha256=ref['decoded_pixel_sha256'])
    elif not case['gate']['eligible']:row['outcome']=case['gate']['outcome']
    else:
        native_path=run/'stage67_native'/f'case{index:03d}.json';assert sha(native_path)==progress['case_sha256'][native_path.name]
        native=json.loads(native_path.read_text(encoding='utf-8'));row.update(outcome=native['outcome'],native_result_sha256=sha(native_path),new_native_decoder_forwards=1)
        if native['outcome']=='decoded_finite':
            result=native['child_result'];array=native_path.with_suffix('.npz');assert sha(array)==result['array_sha256']
            with np.load(array) as saved:pixels=saved['pixels']
            assert pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest()==result['pixel_sha256']
            image=r/case['original_image_path'];assert sha(image)==case['original_image_sha256']
            with Image.open(image) as opened:x=transform(opened.convert('RGB'))[None]
            decoded=torch.from_numpy(pixels)
            with torch.inference_mode():
                psnr=-10*math.log10(float((decoded-x).square().mean()));assert abs(psnr-result['psnr_decoded'])<1e-4
                distance=float(perceptual(x,decoded,normalize=True).mean())
                a=clip_model.encode_image(clip_preprocess(to_pil(x[0]))[None]);b=clip_model.encode_image(clip_preprocess(to_pil(decoded[0]))[None])
                similarity=float(torch.nn.functional.cosine_similarity(a,b).item())
            row.update(metrics=dict(psnr_decoded=psnr,lpips_normalized=distance,clip_clipped=similarity),pixel_sha256=result['pixel_sha256'])
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(row,indent=2),encoding='utf-8');os.replace(temp,path)
    if index%25==0:print(f'Endpoint metrics {index+1}/300',flush=True)
files=sorted(target.glob('case[0-9][0-9][0-9].json'));rows=[json.loads(p.read_text(encoding='utf-8')) for p in files];assert len(rows)==300
groups={str(snr):summarize_group([v for v in rows if v['snr_db']==snr]) for snr in (6.,6.5,7.,7.5,8.,9.)}
value=dict(all_checks_passed=True,script_sha256=sha(__file__),plan_sha256=sha(run/'stage67_endpoint_plan.json'),native_progress_sha256=sha(run/'stage67_native_progress.json'),
    completed_outcomes=300,case_sha256={p.name:sha(p) for p in files},per_snr=groups,no_failure_imputation=True,paper_baseline_ready=False,full_paper_reproduction_complete=False)
(run/'stage67_endpoint_metrics.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='case_sha256'},indent=2))
