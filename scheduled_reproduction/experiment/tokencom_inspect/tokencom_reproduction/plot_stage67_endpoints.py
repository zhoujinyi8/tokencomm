"""Coverage first, then explicitly conditional image quality; no erasure imputation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def plot(root,out,prefix):
    read=lambda n:json.loads((root/'runs'/n).read_text(encoding='utf-8'))
    session=read('stage67_session_audit.json');groups=session['per_snr'];keys=list(groups);snrs=np.array([float(v) for v in keys]);paths=[]
    fig,ax=plt.subplots(figsize=(10.5,5));bottom=np.zeros(len(keys))
    categories=[('clean_reference','Exact-byte clean reference','#2d8c77'),('decoded_finite','Actual finite native reconstruction','#4e94c6'),('erasure_parser','Header parser erasure','#d39b4d'),('erasure_geometry','Geometry erasure','#ba7658'),('erasure_invalid_pixels','Invalid-pixel erasure','#a34b6c'),('erasure_native','Native decoding failure','#6d6179'),('erasure_timeout','Decoding timeout','#555555')]
    for category,label,color in categories:
        values=np.array([groups[k]['outcomes'].get(category,0) for k in keys])
        if not values.any():continue
        ax.bar(np.arange(len(keys)),values,bottom=bottom,color=color,label=label,width=.68);bottom+=values
    for i,k in enumerate(keys):ax.text(i,51,f"{groups[k]['decoded_frames']}/50 decoded",ha='center',fontsize=9)
    ax.set_xticks(np.arange(len(keys)),keys);ax.set_xlabel('SNR (dB)');ax.set_ylabel('All received frames retained');ax.set_ylim(0,60);ax.grid(axis='y',alpha=.18)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,fontsize=9)
    fig.suptitle('Single-pass Cheng receiver outcomes: fixed 50-frame denominator at every SNR',fontsize=13)
    fig.tight_layout(rect=(0,.08,1,.94))
    for ext in ('svg','png'):
        p=out/(prefix+'_接收覆盖与擦除.'+ext);fig.savefig(p,dpi=155,bbox_inches='tight');paths.append(p)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.6))
    for ax,field,label in zip(axes,('psnr_decoded','lpips_normalized','clip_clipped'),('PSNR (dB), higher is better','LPIPS, lower is better','CLIP cosine, higher is better')):
        means=[groups[k]['conditional_decoded_means'] for k in keys];y=[m[field] if m is not None else np.nan for m in means]
        ax.plot(snrs,y,'o-',color='#257a9c')
        for x,value,k in zip(snrs,y,keys):
            if np.isfinite(value):ax.annotate(f"n={groups[k]['decoded_frames']}/50",(x,value),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xlabel('SNR (dB)');ax.set_ylabel(label);ax.grid(alpha=.2);ax.margins(y=.2);ax.set_xlim(5.8,9.2);ax.set_xticks(snrs)
    fig.suptitle('First-run conditional means only: different surviving subsets at each SNR',fontsize=13)
    fig.text(.5,.01,'These are not whole-cohort quality curves. Erasures retain no image/score; a group with no decoded frames has no plotted mean.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.91))
    for ext in ('svg','png'):
        p=out/(prefix+'_成功子集条件质量.'+ext);fig.savefig(p,dpi=155,bbox_inches='tight');paths.append(p)
    plt.close(fig)
    plan=read('stage67_endpoint_plan.json');audit=read('stage67_endpoint_audit.json');by_index={v['case_index']:v for v in audit['per_frame_outcomes']}
    cases=[c for c in plan['cases'] if c['image_index']==0 and c['trial']==0];fig,axes=plt.subplots(1,7,figsize=(14,2.8))
    first=cases[0]
    with Image.open(root/first['original_image_path']) as source:axes[0].imshow(source.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
    axes[0].set_title('Original: image 0',fontsize=10)
    for ax,case in zip(axes[1:],cases):
        row=by_index[case['case_index']]
        if row['outcome']=='decoded_finite':
            with np.load(root/'runs/stage67_native'/f'case{case["case_index"]:03d}.npz') as a:ax.imshow(a['pixels'][0].transpose(1,2,0))
            ax.set_title(f'{case["snr_db"]:g} dB\n{row["metrics"]["psnr_decoded"]:.2f} dB PSNR',fontsize=9)
        elif row['outcome']=='clean_reference':
            ax.set_facecolor('#e9edf0');ax.text(.5,.5,'Byte-exact\nclean reference',ha='center',va='center',fontsize=9);ax.set_title(f'{case["snr_db"]:g} dB',fontsize=9)
        else:
            ax.set_facecolor('#e9edf0');ax.text(.5,.5,'ERASURE\n(no output image)',ha='center',va='center',fontsize=8);ax.set_title(f'{case["snr_db"]:g} dB',fontsize=9)
    for ax in axes:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Fixed image 0 / trial 0; gray panels are explanatory placeholders, never metric inputs',fontsize=11);fig.tight_layout(rect=(0,0,1,.88))
    p=out/(prefix+'_固定坐标诊断.png');fig.savefig(p,dpi=155,bbox_inches='tight');paths.append(p);plt.close(fig)
    return paths
