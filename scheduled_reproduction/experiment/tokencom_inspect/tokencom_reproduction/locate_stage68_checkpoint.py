"""Read-only checkpoint recovery inventory; inspect only relevant recycle metadata."""
import hashlib,json,struct
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;expected='9d06fe8d363b12b18916997469a3076858cab1c73a5d9e7edf00e9107d90c2d7'
matches=[];errors=0;metadata_count=0
for drive in ('C','D','E','G','H'):
    recycle=Path(drive+':/$Recycle.Bin')
    try:users=list(recycle.iterdir())
    except OSError:continue
    for user in users:
        try:entries=list(user.glob('$I*'))
        except OSError:errors+=1;continue
        for entry in entries:
            try:
                data=entry.read_bytes();metadata_count+=1
                if len(data)<28:continue
                version=struct.unpack_from('<Q',data)[0];offset=28 if version==2 else 24
                path=data[offset:].decode('utf-16-le',errors='replace').rstrip('\0')
                if 'cheng_rate_grid66' not in path and not path.lower().endswith('lambda_00015.pt'):continue
                payload=entry.with_name('$R'+entry.name[2:]);candidates=[payload] if payload.is_file() else list(payload.rglob('lambda_00015.pt')) if payload.is_dir() else []
                found=[]
                for candidate in candidates:
                    digest=hashlib.sha256(candidate.read_bytes()).hexdigest();found.append(dict(path=str(candidate),sha256=digest,expected_identity=digest==expected))
                matches.append(dict(original_path=path,recycle_metadata=str(entry),payload_candidates=found))
            except OSError:errors+=1
value=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),expected_checkpoint_sha256=expected,
 original_path_exists=(r/'pretrained/cheng_rate_grid66/lambda_00015.pt').exists(),recycle_metadata_examined=metadata_count,access_errors=errors,relevant_matches=matches,
 matching_payloads=sum(v['expected_identity'] for m in matches for v in m['payload_candidates']),recovery_writes_performed=False)
(r/'runs/stage68_checkpoint_search.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value,indent=2))
