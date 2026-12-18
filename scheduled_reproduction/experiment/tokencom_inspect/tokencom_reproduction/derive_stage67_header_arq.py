"""Preregister then replay a resource-accounted header-only CRC ARQ policy on existing PHY traces."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate
p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'));plan_path=run/'stage67_header_arq_plan.json';transport=read('stage66_transport_audit.json');tp=read('stage66_transport_plan.json')
if args.prepare:
    from datetime import datetime,timezone
    value=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),transport_audit_sha256=sha(run/'stage66_transport_audit.json'),
        header_bytes=34,packet_payload_bytes=5,header_packets=7,
        rule='First seven packets stop at first receiver CRC success (cap32), all remaining packets keep first pass. Preserve wrong CRC acceptances and censoring. Seventh packet also protects one entropy-payload byte.',
        scope='New engineering policy derived from existing recorded packet/attempt samples; no new PHY or image inference. Not a paper protocol claim.',
        feedback_rule='One logical feedback event per header-packet attempt only; actual ACK/NACK bits/airtime remain unspecified.',
        receiver_container_metadata='Same complete custom CH65 header, checkpoint and original-length assumptions as the existing byte study.',
        expected_frames=300,no_performance_based_header_length_selection=True,no_new_phy=True,new_native_decodes=0,paper_baseline_ready=False)
    assert not plan_path.exists();plan_path.write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(dict(plan_sha256=sha(plan_path),header_packets=7)))
else:
    plan=read(plan_path.name);assert plan['source_sha256']==sha(__file__) and plan['transport_audit_sha256']==sha(run/'stage66_transport_audit.json') and transport['complete']
    rows=[];target=run/'stage67_header_arq';target.mkdir(exist_ok=True)
    for name,h in transport['case_sha256'].items():
        path=run/'stage66_transport_cases'/name;assert sha(path)==h;frame=json.loads(path.read_text(encoding='utf-8'))
        source=next(v for v in tp['streams'] if v['image_index']==frame['image_index']);original=(r/source['container_path']).read_bytes();assert sha(r/source['container_path'])==source['container_sha256']
        assert sha(path.with_suffix('.npz'))==frame['trace_arrays_sha256']
        with np.load(path.with_suffix('.npz')) as a:
            sent=a['transmitted_packets'];count=len(sent);attempts=np.ones(count,np.int32);crc=a['trace_crc_valid'];active=a['trace_active'];accepted=[]
            for packet in range(7):
                valid=np.flatnonzero(crc[:,packet]&active[:,packet]);success=bool(len(valid));chosen=int(valid[0]) if success else 31
                assert success or active[:,packet].all();attempts[packet]=chosen+1;accepted.append(success)
            # Independently cross-check against the already audited full-CRC policy stopping indices.
            assert attempts[:7].tolist()==frame['policies']['receiver_crc_arq_padded']['packet_attempts'][:7]
            packets=a['trace_received'][attempts-1,np.arange(count)];blob=packet_bytes(packets,len(original))
            false_accept=sum(accepted[p] and np.any(packets[p]!=sent[p]) for p in range(7))
        out=target/path.with_suffix('.ch65').name;out.write_bytes(blob);total=int(attempts.sum());gate=header_gate(blob)
        rows.append(dict(image_index=frame['image_index'],trial=frame['trial'],snr_db=frame['snr_db'],source_frame_sha256=h,received_path=str(out.relative_to(r)),received_sha256=sha(out),
            initial_packets=count,total_packet_attempts=total,header_packet_attempts=attempts[:7].tolist(),body_packets_transmitted_once=True,
            logical_feedback_events=int(attempts[:7].sum()),forward_wire_bits=104*total,forward_qam_symbols=26*total,
            header_censored_packets=sum(not v for v in accepted),header_wrong_crc_accepted_packets=int(false_accept),
            header_bytes_exact=blob[:34]==original[:34],container_byte_exact=blob==original,receiver_header_gate=gate,
            source_single_pass_qam_symbols=frame['policies']['single_pass_padded']['forward_qam_symbols'],source_full_crc_qam_symbols=frame['policies']['receiver_crc_arq_padded']['forward_qam_symbols']))
    assert len(rows)==300
    groups={}
    for snr in tp['snr_db']:
        subset=[v for v in rows if v['snr_db']==snr];assert len(subset)==50 and len({(v['image_index'],v['trial']) for v in subset})==50
        groups[str(snr)]=dict(frames=50,header_exact_frames=sum(v['header_bytes_exact'] for v in subset),parseable_geometry_frames=sum(v['receiver_header_gate']['eligible'] for v in subset),
            container_exact_frames=sum(v['container_byte_exact'] for v in subset),header_wrong_crc_accepted_packets=sum(v['header_wrong_crc_accepted_packets'] for v in subset),
            header_censored_packets=sum(v['header_censored_packets'] for v in subset),
            mean_forward_qam_symbols=math.fsum(v['forward_qam_symbols'] for v in subset)/50,
            mean_logical_feedback_events=math.fsum(v['logical_feedback_events'] for v in subset)/50,
            mean_single_pass_qam_symbols=math.fsum(v['source_single_pass_qam_symbols'] for v in subset)/50,
            mean_full_crc_qam_symbols=math.fsum(v['source_full_crc_qam_symbols'] for v in subset)/50)
    value=dict(all_checks_passed=True,script_sha256=sha(__file__),plan_sha256=sha(plan_path),source_transport_audit_sha256=sha(run/'stage66_transport_audit.json'),
        frames=300,per_snr=groups,rows=rows,no_new_phy=True,new_native_decodes=0,feedback_airtime_included=False,not_image_quality_results=True,paper_baseline_ready=False)
    (run/'stage67_header_arq_ledger.json').write_text(json.dumps(value,indent=2),encoding='utf-8');summary={k:v for k,v in value.items() if k!='rows'};summary['detailed_rows_sha256']=sha(run/'stage67_header_arq_ledger.json')
    (run/'stage67_header_arq_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
