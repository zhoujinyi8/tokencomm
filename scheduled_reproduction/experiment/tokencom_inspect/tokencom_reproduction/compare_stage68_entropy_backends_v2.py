"""Seeded native entropy-only compatibility corpus, independent of missing weights."""
import hashlib,importlib.util,json,os,random,faulthandler
faulthandler.enable()
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
build=read('stage68_native_build.json');old=read('stage65_native_build.json')['extensions'][0]
handle=os.add_dll_directory(str(r.parents[1]/'cheng_build/llvm-mingw-20261117-ucrt-x86_64/bin'))
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
assert sha(old['output'])==old['binary_sha256'] and sha(build['output'])==build['binary_sha256']
original=load('ans',old['output']);bounded=load('ans_bound68',build['output'])
planpath=run/'stage68_entropy_corpus_v2_plan.json'
plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),seed=680029,cases=1000,
 lengths=[16,32,63,128,257,512,768,1024],cdf=[[0,10000,35000,65536],[0,100,65500,65536]],cdf_sizes=[4,4],offsets=[-2,5],
 symbol_values=[-100000,-20,-1,0,1,2,5,20,1000,100000],
 truncation='Remove one final 32-bit word, then request the original full symbol sequence through both bounded APIs. Every truncation must be rejected; original backend is never called on malformed inputs.',
 acceptance='Every complete input has identical encoder bytes and exact original/bounded decoded symbols through bulk and interleaved streaming APIs.',
 no_model_inference=True,no_training=True,does_not_replace_110_clean_image_gate=True)
assert not planpath.exists();planpath.write_text(json.dumps(plan,indent=2),encoding='utf-8')
rng=random.Random(plan['seed']);rows=[]
for i in range(plan['cases']):
    print('corpus case',i,flush=True)
    size=plan['lengths'][i%len(plan['lengths'])];indexes=[rng.randrange(2) for _ in range(size)];symbols=[rng.choice(plan['symbol_values']) for _ in range(size)]
    args=(indexes,plan['cdf'],plan['cdf_sizes'],plan['offsets'])
    a=original.RansEncoder().encode_with_indexes(symbols,*args);b=bounded.RansEncoder().encode_with_indexes(symbols,*args);assert a==b
    assert original.RansDecoder().decode_with_indexes(a,*args)==symbols
    assert bounded.RansDecoder().decode_with_indexes(b,*args)==symbols
    d=bounded.RansDecoder();d.set_stream(b);cut=size//2
    first=d.decode_stream(indexes[:cut],*args[1:])
    other=bounded.RansDecoder();other.set_stream(b);assert other.decode_stream(indexes,*args[1:])==symbols
    assert first+d.decode_stream(indexes[cut:],*args[1:])==symbols
    errors=[]
    for mode in ('bulk','stream'):
        try:
            if mode=='bulk':bounded.RansDecoder().decode_with_indexes(b[:-4],*args)
            else:
                t=bounded.RansDecoder();t.set_stream(b[:-4]);t.decode_stream(*args)
        except RuntimeError as exc:
            reason=str(exc);assert reason.startswith(('boundary_eof:','boundary_format:')),reason;errors.append(reason)
        else:raise AssertionError('Truncated full sequence accepted')
    rows.append(dict(case=i,symbols=size,encoded_bytes=len(a),encoded_sha256=hashlib.sha256(a).hexdigest(),complete_roundtrip_exact=True,truncation_errors=errors))
    if i%100==0:print('Entropy compatibility',i+1,'/1000',flush=True)
value=dict(all_checks_passed=True,plan_sha256=sha(planpath),source_sha256=sha(__file__),cases=1000,complete_encoder_bytes_exact=1000,original_complete_decodes_exact=1000,bounded_complete_decodes_exact=1000,interleaved_stream_decodes_exact=1000,truncations_rejected=2000,
 original_backend_sha256=old['binary_sha256'],bounded_backend_sha256=build['binary_sha256'],rows=rows,
 no_model_inference=True,clean_image_compatibility_established=False,paper_baseline_ready=False)
(run/'stage68_entropy_corpus_v2.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='rows'},indent=2))
