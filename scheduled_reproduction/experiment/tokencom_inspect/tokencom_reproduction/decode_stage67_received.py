"""One isolated native decode; setup readiness is distinct from channel decoding failure."""
import argparse,ctypes,hashlib,json,math,os
from pathlib import Path
if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
p=argparse.ArgumentParser();p.add_argument('--case',type=int,required=True);p.add_argument('--attempt',type=int,required=True);args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan_path=run/'stage67_endpoint_plan.json';plan=json.loads(plan_path.read_text(encoding='utf-8'));case=plan['cases'][args.case]
assert case['case_index']==args.case and args.case in plan['native_indices']
for n in ('decode_stage67_received.py','cheng_runtime.py','cheng_stream_container.py','cheng_endpoint_policy.py'):assert sha(r/n)==plan['source_sha256'][n]
path=r/case['received_path'];assert sha(path)==case['received_sha256'] and path.stat().st_size<=plan['maximum_input_bytes']
from cheng_endpoint_policy import header_gate
from cheng_stream_container import unpack
assert header_gate(path.read_bytes())['eligible'];parsed=unpack(path.read_bytes())
import torch
torch.set_num_threads(plan['decoder_threads'])
from cheng_runtime import activate
activate()
import numpy as np
from PIL import Image
from compressai.zoo.image import model_architectures
checkpoint=r/plan['checkpoint_path'];assert sha(checkpoint)==plan['checkpoint_sha256']
state=torch.load(checkpoint,map_location='cpu',weights_only=True);model=model_architectures['cheng2020-anchor'].from_state_dict(state['state_dict']).eval();model.update(force=True)
target=run/'stage67_native';target.mkdir(exist_ok=True);prefix=target/f'case{args.case:03d}'
identity=dict(case_index=args.case,attempt=args.attempt,plan_sha256=sha(plan_path),received_sha256=case['received_sha256'],checkpoint_sha256=plan['checkpoint_sha256'],child_sha256=sha(__file__),pid=os.getpid())
prefix.with_suffix('.ready.json').write_text(json.dumps(identity,indent=2),encoding='utf-8')
try:
    torch.set_num_threads(plan['decoder_threads'])
    with torch.inference_mode():pixels=model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
except Exception as exc:
    result=dict(identity,outcome='erasure_native',error_type=type(exc).__name__,error=str(exc)[:400])
else:
    if not (pixels.shape==(1,3,256,256) and pixels.dtype==np.float32 and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1):
        result=dict(identity,outcome='erasure_invalid_pixels')
    else:
        image=r/case['original_image_path'];assert sha(image)==case['original_image_sha256']
        with Image.open(image) as opened:original=np.asarray(opened.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/np.float32(255)
        mse=float(np.mean(np.square(pixels-original),dtype=np.float64));assert mse>0 and math.isfinite(mse)
        array=prefix.with_suffix('.npz');np.savez_compressed(array,pixels=pixels)
        result=dict(identity,outcome='decoded_finite',pixel_sha256=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),
            array_sha256=sha(array),psnr_decoded=-10*math.log10(mse),encoder_called=False)
prefix.with_suffix('.child.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
