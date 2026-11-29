"""Failures remain in denominators; infrastructure and imputed quality fail closed."""
import copy
from cheng_endpoint_policy import header_gate,summarize_group
from cheng_stream_container import pack


def verify():
    checks=[];good=pack('cheng2020-anchor',1,256,256,(4,4),[b'1234',b'5678'])
    assert header_gate(good)['eligible'];checks.append('fixed-geometry clean container accepted')
    assert header_gate(b'bad')['outcome']=='erasure_length';checks.append('short input classified before native call')
    assert header_gate(bytes(65537))['outcome']=='erasure_length';checks.append('oversize input refused')
    bad=bytearray(good);bad[0]^=1
    assert header_gate(bytes(bad))['outcome']=='erasure_parser';checks.append('damaged header retained as parser erasure')
    assert header_gate(pack('cheng2020-anchor',1,512,256,(4,4),[b'a',b'b']))['outcome']=='erasure_geometry';checks.append('unexpected dimensions refused')
    values=dict(psnr_decoded=20.,lpips_normalized=.4,clip_clipped=.6)
    rows=[dict(image_index=0,trial=0,outcome='decoded_finite',metrics=values),dict(image_index=1,trial=0,outcome='erasure_native',metrics=None)]
    v=summarize_group(rows,2);assert v['frames']==2 and v['decoded_frames']==1 and v['whole_group_means'] is None and v['conditional_decoded_means']==values
    checks.append('failure denominator retained; conditional mean labeled')
    def rejected(data):
        try:summarize_group(data,2)
        except ValueError:return True
        return False
    bad=copy.deepcopy(rows);bad[1]['metrics']=values;assert rejected(bad);checks.append('erasure metric imputation refused')
    bad=copy.deepcopy(rows);bad[1]['outcome']='infrastructure_failure';assert rejected(bad);checks.append('setup failure cannot masquerade as channel erasure')
    bad=copy.deepcopy(rows);bad[1].update(image_index=0);assert rejected(bad);checks.append('duplicate frame refused')
    bad=copy.deepcopy(rows);bad[0]['metrics']['psnr_decoded']=float('nan');assert rejected(bad);checks.append('nonfinite decoded metric refused')
    v=summarize_group([dict(image_index=i,trial=0,outcome='erasure_timeout',metrics=None) for i in (0,1)],2)
    assert v['conditional_decoded_means'] is None and v['whole_group_means'] is None;checks.append('all-erasure group has no quality mean')
    return dict(passed=len(checks),failed=0,checks=checks)


if __name__=='__main__':print(verify())
