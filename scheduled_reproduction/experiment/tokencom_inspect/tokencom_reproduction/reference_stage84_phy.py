"""Independent NumPy replay of single-transmission padded packet decisions.

The conventional CRC11 / rate-1/2 convolution / 16-QAM code and deterministic
channel realizations are fixed by the stage84 protocol. No TensorFlow imports.
"""
import argparse
import json
import numpy as np

import cache_stage84_phy as phy


def crc11(payload):
    phy.check(payload.ndim==2 and payload.shape[1]==40 and np.isin(payload,(0,1)).all(),"source bits")
    remainder = np.pad(payload.astype(np.uint8),((0,0),(0,11)))
    taps = 11 - np.array([11,10,9,5,0])
    for j in range(40):
        remainder[:,j+taps] ^= remainder[:,j,None]
    return remainder[:,40:]


def encode(bits):
    x = np.pad(bits,((0,0),(2,0)))
    g1 = x[:,2:] ^ x[:,:-2]
    return np.stack((g1,g1 ^ x[:,1:-1]),axis=-1).reshape(len(x),-1)


def points(bits):
    signed = 1 - 2*bits.astype(np.float32)
    components = signed[...,:2] * (2-signed[...,2:])
    return ((components[...,0]+1j*components[...,1])/np.sqrt(np.float32(10))).astype(np.complex64)


def demap(rx, variance):
    labels = ((np.arange(16)[:,None] >> np.arange(3,-1,-1))&1).astype(bool)
    score = -np.square(np.abs(rx[...,None]-points(labels)))/variance
    # Positive log odds favor 1, all 16 equiprobable points enter the APP.
    scores=[]
    for b in labels.T:
        scores.append(np.logaddexp.reduce(score[...,b],axis=-1)-np.logaddexp.reduce(score[...,~b],axis=-1))
    return np.stack(scores,axis=-1).reshape(len(rx),-1)


def decode(odds):
    n = len(odds)
    ll = odds.reshape(n,-1,2)
    head = np.arange(4)[:,None]
    old = np.arange(2)[None,:]
    prior = (head%2)*2+old
    first = (head//2)^old
    signs = np.stack((first,first^(head%2)),axis=2).astype(np.float32)
    signs = 1-2*signs
    path = np.full((n,4),np.inf,dtype=np.float32)
    path[:,0] = 0
    trace = []
    for step in range(ll.shape[1]):
        delta = (signs*ll[:,step,None,None,:]).sum(axis=-1)
        costs = path[:,prior]+delta
        trace.append((head[:,0]%2)*2+np.argmin(costs,axis=2))
        path = costs.min(axis=2)
    state = path.argmin(axis=1)
    msg = np.empty((n,len(trace)),dtype=np.uint8)
    for j in reversed(range(len(trace))):
        msg[:,j] = state//2
        state = trace[j][np.arange(n),state]
    return msg


class Reference:
    def receive(self,tx,i,db,permutation_base=phy.PERM_BASE,noise_base=phy.NOISE_BASE,noiseless=False):
        phy.validate_ids(tx)
        p = np.random.default_rng(permutation_base+i).permutation(256)
        sent = tx[p].reshape(4,64).T.copy()
        bits = ((sent[...,None]>>np.arange(9,-1,-1))&1).reshape(64,40).astype(np.uint8)
        coded = encode(np.concatenate((bits,crc11(bits)),axis=1))
        symbols = points(np.pad(coded,((0,0),(0,2))).reshape(64,26,4))
        variance = np.float32(10**(-db/10))
        if not noiseless:
            symbols += phy.noise_for_image(noise_base,i,db,variance)
        out = decode(demap(symbols,variance)[:,:102])
        words = out[:,:40]
        packet = (words.reshape(64,4,10)@(1<<np.arange(9,-1,-1))).astype("<i4")
        crc = (crc11(words)!=out[:,40:]).any(axis=1)
        oracle = (packet!=sent).any(axis=1)
        def restore(values):
            result = np.empty(256,dtype=values.dtype)
            result[p]=values
            return result
        return dict(transmitted=tx,received=restore(packet.T.ravel()),
                    oracle_token_mask=restore(np.tile(oracle,4)),crc_token_mask=restore(np.tile(crc,4)))


def compare(archived=False):
    link = Reference()
    evidence = json.loads(phy.SUMMARY.read_bytes()) if not archived else None
    rows = evidence["rows"] if not archived else [
        dict(stem=f"snr{index}_image{i:02d}_trial0",image_index=i,snr_db=s)
        for s,index in phy.SNR_INDEX.items() for i in range(10)]
    for r in rows:
        stem = r["stem"]
        i, db = r["image_index"],r["snr_db"]
        directory = phy.RUN/"stage61_matched_padded_inputs" if archived else phy.DEST
        path = directory/(stem+".npz")
        if not archived:
            phy.check(phy.file_sha(path)==r["phy_sha256"],"archive pin")
        with np.load(path,allow_pickle=False) as values:
            args = (phy.OLD_PERM,phy.OLD_NOISE) if archived else ()
            result = link.receive(values["transmitted"].astype("<i4"),i,db,*args)
            for k,v in result.items():
                err = int((v!=values[k]).sum())
                phy.check(err==0,f"{stem} {k} {err} mismatches")
    print("Exact NumPy channel replay",len(rows),"frames,",256*len(rows),"IDs and both packet masks")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical",action="store_true")
    args=p.parse_args()
    if args.historical:
        phy.historical(Reference())
    compare(args.historical)
