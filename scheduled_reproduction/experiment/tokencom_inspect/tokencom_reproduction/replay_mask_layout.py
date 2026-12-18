"""Channel-only factorial replay. No MaskGIT inference, model training or evaluation images."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

import cache_stage84_phy as phy
import cache_stage85_phy as extra
import reference_stage84_phy as ref

RUN = phy.RUN
PLAN = "4bb8b00b341b19074c34f2dc53504be061544a31f752feeec12de175856a5ed2"
PINS = {84: "dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8", 85: "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"}
TOKENS = "065c21664401a92b976ffd1d86d4502b6f56c7c991fd8a8b37620a98a45a0f62"


def pinned(path,pin):
    raw = path.read_bytes()
    phy.check(sha256(raw).hexdigest() == pin, path.name)
    return json.loads(raw)


def receive(tx, permutation, noise, variance, continuous):
    phy.validate_ids(tx)
    sent = tx[permutation].reshape(4,64).T.copy()
    bits = ((sent[...,None] >> np.arange(9,-1,-1)) & 1).reshape(64,40).astype(np.uint8)
    coded = ref.encode(np.concatenate([bits,ref.crc11(bits)],axis=1))
    phy.check(coded.shape == (64,102), "encoded length")
    # Two adjacent 102-bit packets fill 51 symbols when transmitted continuously.
    blocks = coded.reshape(32,51,4) if continuous else np.pad(coded,((0,0),(0,2))).reshape(64,26,4)
    modulated = ref.points(blocks)
    modulated += noise.ravel()[:modulated.size].reshape(modulated.shape)
    soft = ref.demap(modulated,variance)
    llrs = soft.reshape(64,102) if continuous else soft[:,:102]
    decoded = ref.decode(llrs)
    payload = decoded[:,:40]
    packets = (payload.reshape(64,4,10) @ (1 << np.arange(9,-1,-1))).astype("<i4")
    failed = (ref.crc11(payload) != decoded[:,40:]).any(axis=1)
    damaged = (packets != sent).any(axis=1)

    def restore(x):
        y = np.empty(256, dtype=x.dtype)
        y[permutation] = x
        return y
    rx = restore(packets.T.ravel())
    return dict(rx_sha256=sha256(rx.tobytes()).hexdigest(), before_bits=phy.bitmap(rx != tx),
                oracle_bits=phy.bitmap(restore(np.tile(damaged,4))),
                crc_bits=phy.bitmap(restore(np.tile(failed,4))),
                bit_errors=int(np.count_nonzero(payload != bits)), symbols=int(modulated.size))


def save(path, data):
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    phy.check(path.read_bytes() == raw, "changed replay "+path.name)


def main():
    plan = pinned(RUN/"stage87_layout_plan.json", PLAN)
    tokens = RUN/"stage84_tokens.npz"
    phy.check(phy.file_sha(tokens)==TOKENS, "token digest")
    with np.load(tokens,allow_pickle=False) as data:
        vectors = data["tokens"]
    refs = {r["stem"]:r for s in (84,85)
            for r in pinned(RUN/f"stage{s}_phy.json",PINS[s])["rows"]}
    output = []
    loops = 0
    for t in plan["trials"]:
        trial = []
        for i,tx in enumerate(vectors):
            phy.validate_ids(tx)
            shuffled = phy.layout(phy.PERM_BASE+i)[0]
            for db in plan["snr_db"]:
                stem = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
                r = refs[stem]
                phy.check(sha256(tx.tobytes()).hexdigest()==r["tx_sha256"],stem)
                var = np.float32(10**(-db/10))
                noise = phy.noise_for_image(extra.noise_base(t) if t else phy.NOISE_BASE,i,db,var)
                for name in plan["layouts"]:
                    perm = shuffled if name.startswith("shuffled") else np.arange(256)
                    cont = name.endswith("continuous")
                    if t==1 and db==6:
                        zero = receive(tx,perm,np.zeros_like(noise),var,cont)
                        phy.check(zero["rx_sha256"]==r["tx_sha256"] and zero["bit_errors"]==0
                                  and all(int(zero[k],16)==0 for k in ("crc_bits","oracle_bits","before_bits")),
                                  "noiseless round trip")
                        loops += 1
                    result = receive(tx,perm,noise,var,cont)
                    if name=="shuffled_padded":
                        phy.check(all(result[k]==r[k] for k in ("rx_sha256","before_bits","oracle_bits",
                                                                "crc_bits","symbols")), "baseline "+stem)
                    trial.append(dict(trial=t,image_index=i,snr_db=db,layout=name,**result))
        phy.check(len(trial)==320,"layout count")
        save(RUN/f"stage87_layout_t{t}.json",dict(plan_sha256=PLAN,trial=t,rows=trial))
        output.extend(trial)
        print("Matched 80 earlier frames and computed 240 alternatives in draw",t,flush=True)
    phy.check(loops==160 and len(output)==1600,"grid")
    save(RUN/"stage87_layout_rows.json",dict(plan_sha256=PLAN,rows=output))
    print("Verified 160 noiseless round trips, 400 source frames and 1200 channel variants.")


if __name__=="__main__":
    main()
