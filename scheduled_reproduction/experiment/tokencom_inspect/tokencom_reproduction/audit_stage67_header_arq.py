"""Independent first-valid-CRC selection and integer wire-ledger audit for header-only replay."""
import hashlib,json
from pathlib import Path
import numpy as np
from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_header_arq_plan.json');ledger=read('stage67_header_arq_ledger.json');summary=read('stage67_header_arq_summary.json');ta=read('stage66_transport_audit.json');tp=read('stage66_transport_plan.json')
assert ledger['all_checks_passed'] and ledger['plan_sha256']==sha(run/'stage67_header_arq_plan.json') and ledger['script_sha256']==sha(r/'derive_stage67_header_arq.py')==plan['source_sha256']
assert summary['detailed_rows_sha256']==sha(run/'stage67_header_arq_ledger.json') and len(ledger['rows'])==300
for row in ledger['rows']:
    s=tp['snr_db'].index(row['snr_db']);name=f'snr{s}_image{row["image_index"]:02d}_trial{row["trial"]}.json';path=run/'stage66_transport_cases'/name
    assert sha(path)==row['source_frame_sha256']==ta['case_sha256'][name];frame=json.loads(path.read_text(encoding='utf-8'))
    source=next(v for v in tp['streams'] if v['image_index']==row['image_index']);original=(r/source['container_path']).read_bytes()
    with np.load(path.with_suffix('.npz')) as a:
        count=len(a['transmitted_packets']);selected=[]
        for packet in range(count):
            if packet<7:
                passing=[j for j in range(32) if a['trace_active'][j,packet] and a['trace_crc_valid'][j,packet]]
                chosen=passing[0] if passing else 31
            else:chosen=0
            selected.append(chosen)
        final=a['trace_received'][selected,np.arange(count)];received=packet_bytes(final,len(original))
    attempts=sum(j+1 for j in selected);feedback=sum(j+1 for j in selected[:7])
    assert row['header_packet_attempts']==[j+1 for j in selected[:7]] and row['total_packet_attempts']==attempts and row['logical_feedback_events']==feedback
    assert row['forward_qam_symbols']==26*attempts and row['forward_wire_bits']==104*attempts and all(v==0 for v in selected[7:])
    assert (r/row['received_path']).read_bytes()==received and sha(r/row['received_path'])==row['received_sha256']
    assert row['header_bytes_exact']==(received[:34]==original[:34]) and row['container_byte_exact']==(received==original) and row['receiver_header_gate']==header_gate(received)
value=dict(all_checks_passed=True,script_sha256=sha(__file__),plan_sha256=ledger['plan_sha256'],ledger_sha256=sha(run/'stage67_header_arq_ledger.json'),
    summary_sha256=sha(run/'stage67_header_arq_summary.json'),frames_verified=300,header_correct_frames=sum(v['header_bytes_exact'] for v in ledger['rows']),
    all_frames_parseable=sum(v['receiver_header_gate']['eligible'] for v in ledger['rows'])==300,no_new_phy=True,no_new_image_inference=True,
    feedback_airtime_included=False,quality_equivalence_established=False,paper_baseline_ready=False)
(run/'stage67_header_arq_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value,indent=2))
