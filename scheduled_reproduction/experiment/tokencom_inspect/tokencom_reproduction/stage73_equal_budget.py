"""Paired hard forward budget test using first acceptance timestamps.

A frame reserves a fixed integer number of packet slots from its public length.
It pays for metadata before transmitting data and cannot start a retry round
unless every pending packet in that round fits. Under first-success stopping,
the first recorded successful round fits iff all earlier rounds fit. No cap or
policy is selected by truth, and unspent slots cannot be moved to other frames.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'runs'
MODES = {'packet':0,'crc32_early':1,'ecc_early':5}
PERCENT = (100,125,150,175,200,250,300,350,400)


def read(n):
    return json.loads((RUN/n).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(rows, pct, copies):
    slots = [n*pct//100 for n,_ in rows]
    result = dict(frames=len(rows),total_reserved_qam=26*sum(slots),policies={})
    baseline = None
    for mode,fee in MODES.items():
        accepted,correct = set(),set()
        for i,((n,r),budget) in enumerate(zip(rows,slots)):
            assert n<=budget and r[mode]['attempts']>=n
            # One chronological stopping time per strictly first-success mode.
            reserved = fee*copies
            allowed = r[mode]['accepted'] and r[mode]['attempts']<=budget-reserved
            if allowed:
                accepted.add(i)
                if r[mode]['exact']:
                    correct.add(i)
        if mode=='packet':
            baseline = correct
        result['policies'][mode] = dict(reserved_metadata_qam_per_frame=26*fee*copies,
            exact=len(correct),damaged=len(accepted-correct),erased=len(rows)-len(accepted),
            gained_exact_vs_packet=len(correct-baseline),lost_exact_vs_packet=len(baseline-correct))
        assert len(correct)==len(baseline)+len(correct-baseline)-len(baseline-correct)
    return result


def run():
    audit = read('stage73_frame_audit.json')
    assert audit['all_checks_passed']
    for p,h in audit['sha256'].items():
        assert sha(ROOT/p)==h
    rows = []
    for i,v in enumerate(read('stage73_frame_cases.json')['cases']):
        assert v['case_index']==i
        n = v['caps']['1']['packet']['attempts']
        full = v['caps']['32']
        for mode in MODES:
            for cap,policies in v['caps'].items():
                short = policies[mode]
                # Every admitted shorter prefix must already be the full stop.
                assert short['attempts']<=full[mode]['attempts']
                if short['accepted'] or int(cap)>=full[mode]['rounds']:
                    assert short==full[mode]
        rows.append((n,full))
    assert len(rows)==300
    groups = {str(copies):{str(p):evaluate(rows,p,copies) for p in PERCENT} for copies in (1,2)}
    for p in PERCENT:
        single = groups['1'][str(p)]['policies']
        double = groups['2'][str(p)]['policies']
        assert single['packet']==double['packet']
        assert all(single[k]['exact']>=double[k]['exact'] for k in MODES)
    for group in groups.values():
        for mode in MODES:
            exact = [v['policies'][mode]['exact'] for v in group.values()]
            assert exact==sorted(exact)
    out = dict(stage=73,script_sha256=sha(Path(__file__)),audit_sha256=sha(RUN/'stage73_frame_audit.json'),
               method='Post-hoc paired hard-budget sensitivity. Before round 1 reserve floor(initial_data_packets * percent / 100) slots per frame, each 26 forward QAM. Metadata costs count against this same reservation. Only whole rounds. No slot pooling. Per-packet cap 32.',
               assumptions='Correct reliable control. Cost one or two transmissions per started 5 metadata bytes. This is a charge sensitivity, not simulated control reliability. Reverse channel airtime excluded. Same 300 development frames.',
               checked_first_acceptance_against_all_recorded_caps=True,
               by_metadata_copies_then_budget_percent=groups,paper_baseline_ready=False)
    data = (json.dumps(out,indent=2)+'\n').encode()
    path = RUN/'stage73_equal_budget.json'
    if path.exists():
        assert path.read_bytes()==data
    else:
        with path.open('xb') as f:
            f.write(data)
    for copies,group in groups.items():
        print('metadata cost multiplier',copies)
        for p,v in group.items():
            print(p,[(k,*[d[m] for m in ('exact','damaged','gained_exact_vs_packet','lost_exact_vs_packet')])
                     for k,d in v['policies'].items()])


if __name__=='__main__':
    run()
