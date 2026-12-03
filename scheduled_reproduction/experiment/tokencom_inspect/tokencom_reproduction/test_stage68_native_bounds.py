"""Actual diagnostic extension checks; requires Cheng native environment, outside CI."""
import hashlib,importlib.util,json,os
from pathlib import Path
def verify():
    r=Path(__file__).resolve().parent;work=r.parents[1]
    build=json.loads((r/'runs/stage68_native_build.json').read_text(encoding='utf-8'))
    handle=os.add_dll_directory(str(work/'cheng_build/llvm-mingw-20261117-ucrt-x86_64/bin'))
    path=Path(build['output']);assert hashlib.sha256(path.read_bytes()).hexdigest()==build['binary_sha256']
    spec=importlib.util.spec_from_file_location('ans_bound68',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    cdfs=[[0,10000,35000,65536]];sizes=[4];offsets=[0]
    symbols=[0,1,-20,1000]*256;indexes=[0]*len(symbols)
    encoded=m.RansEncoder().encode_with_indexes(symbols,indexes,cdfs,sizes,offsets)
    checks=[]
    assert m.RansDecoder().decode_with_indexes(encoded,indexes,cdfs,sizes,offsets)==symbols;checks.append('native bulk roundtrip including bypass symbols')
    for name,data in [('empty',b''),('short',b'1234'),('unaligned',encoded+b'X')]:
        for api in ('set_stream','decode_with_indexes'):
            try:
                d=m.RansDecoder()
                if api=='set_stream':d.set_stream(data)
                else:d.decode_with_indexes(data,indexes,cdfs,sizes,offsets)
            except RuntimeError as exc:assert str(exc).startswith('boundary_format:')
            else:raise AssertionError('Invalid format accepted')
        checks.append(name+' stream refused by both APIs')
    for api in ('bulk','stream'):
        try:
            d=m.RansDecoder()
            if api=='bulk':d.decode_with_indexes(encoded[:-4],indexes,cdfs,sizes,offsets)
            else:d.set_stream(encoded[:-4]);d.decode_stream(indexes,cdfs,sizes,offsets)
        except RuntimeError as exc:assert str(exc).startswith('boundary_eof:'),str(exc)
        else:raise AssertionError('Truncated entropy body accepted')
        checks.append(api+' exhaustion refused before read')
    d=m.RansDecoder();d.set_stream(encoded)
    first=d.decode_stream(indexes[:10],cdfs,sizes,offsets)
    other=m.RansDecoder();other.set_stream(encoded);assert other.decode_stream(indexes[:10],cdfs,sizes,offsets)==symbols[:10]
    rest=d.decode_stream(indexes[10:],cdfs,sizes,offsets);assert first+rest==symbols;checks.append('interleaved instances restore their active bounds')
    d.set_stream(encoded);assert d.decode_stream(indexes,cdfs,sizes,offsets)==symbols;checks.append('decoder reuse resets bounds and state')
    return dict(passed=len(checks),failed=0,checks=checks,binary_sha256=build['binary_sha256'],test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_extension_executed=True,model_inference_performed=False)
if __name__=='__main__':
    v=verify();p=Path(__file__).resolve().parent/'runs/stage68_native_contracts.json';p.write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v,indent=2))
