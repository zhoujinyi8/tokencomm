"""Asset-free verification of the disjoint 40-image extension and 120 control scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT/"evidence" if (ROOT/"evidence").is_dir() else ROOT.parents[2]/"evidence"
NAMES = ("residual_ter","psnr_raw","lpips_normalized","clip_clipped")
SEEDS = (20261124,20261125,20261126)
SNRS = (6,8)
PINS = {
    "analysis_plan":"1d12edce3859753aca618a366c768d6248ad1e14b9b48e32c69300ca64f264d5",
    "sionna_check":"89155f83c1f4b5153e9fde3f42404d6b963379593558b6aeb363f8325b6fce1e",
    "images":"fcf5193ef5bc81c6477d79bcfdc5bce7d5469846bc66b8a3a733ba1d70a8e01a",
    "phy":"dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8",
    "phy_lock":"4013fd03f0460f191776b3805561a457cb4fa541960eb8aa6b31e76dfa52173c",
    "plan":"b655e548d87c2d9c41dee7a1b0db29a8dde784c83b574ad88ca7b0f20f47b65a",
    "score_lock":"67047db8fdb785b55a48d648c84171577f693e902d64ea5d26e14a6a86891cff",
}


def check(condition, message):
    if not condition:
        raise ValueError("Stage84: "+str(message))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(folder, name, expected=None):
    raw = (Path(folder)/("stage84_"+name+".json")).read_bytes()
    pin = sha(raw)
    check(expected is None or pin==expected,"digest "+name)
    return json.loads(raw),pin


def record_hash(record):
    return sha(json.dumps(record,indent=2,allow_nan=False).encode())


def write_once(path, data):
    path = Path(path)
    raw = (json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"inconsistent artifact "+path.name)


def bits(value):
    check(isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value), "bad bitmap")
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8),bitorder="big").astype(bool)


def draws():
    # Image order is rank-major, with ten classes at each rank.
    rng = np.random.default_rng(8406)
    return rng.integers(0,4,size=(20000,4,10)).reshape(20000,40)*10 + np.arange(40)%10


def labelled(vector):
    return dict(zip(NAMES,vector.tolist()))


def paired(delta, sample):
    check(delta.shape==(40,4) and np.isfinite(delta).all(), "40 paired images")
    v = delta.reshape(4,10,4).mean(axis=0)
    means = delta.mean(axis=0)
    omitted = (v.sum(axis=0)-v)/9
    # Keep the 40 observations in one fixed order. One metric at a time bounds memory.
    results = {}
    for j,name in enumerate(NAMES):
        values = delta[:,j]
        percentiles = np.quantile(values[sample].mean(axis=1),[.025,.975])
        results[name] = dict(mean=float(means[j]),ci95=percentiles.tolist(),
              by_class=v[:,j].tolist(),by_image=values.tolist(),
              improved_images=int((values*(1 if j in (1,3) else -1)>0).sum()),
              leave_one_class_out=[float(omitted[:,j].min()),float(omitted[:,j].max())])
    return results


def score(record, pin, key, role, parents, image, digest, errors):
    """Rebuild the local score JSON and cache SHA from the exported values."""
    check(record_hash(record)==pin, "score digest "+key)
    r = record["score"]
    check(record==dict(key=key,role=role,parents=parents,errors=errors,score=r),"score parent "+key)
    i = image["image_index"]
    fields = {"image_index","source_sha256","ids_sha256","lock_sha256","pixel_sha256","cache_sha256",*NAMES[1:]}
    if i<10:
        fields.add("png_sha256")
    check(set(r)==fields and r["lock_sha256"]==PINS["score_lock"] and r["image_index"]==i
          and r["source_sha256"]==image["image_sha256"] and r["ids_sha256"]==digest,"score identity "+key)
    for name in fields:
        if name.endswith("_sha256"):
            check(re.fullmatch("[0-9a-f]{64}",r[name]),"digest format")
    check(r["cache_sha256"]==record_hash({k:v for k,v in r.items() if k!="cache_sha256"}),"cache "+key)
    check(type(errors) is int and 0<=errors<=256 and all(math.isfinite(r[k]) for k in NAMES[1:])
          and r["lpips_normalized"]>=0 and abs(r["clip_clipped"])<=1.00001,"metric range "+key)
    return [errors/256]+[r[k] for k in NAMES[1:]]


def verify(folder=DEFAULT):
    docs = {k:read(folder,k,h)[0] for k,h in PINS.items()}
    cross = docs["sionna_check"]
    check(cross["all_checks_passed"] and cross["source_phy_sha256"]==PINS["phy"]
          and cross["frames"]==80 and cross["positions_per_array"]==20480
          and not any(cross["mismatches"].values()),"independent channel replay")
    controls,pin = read(folder,"controls")
    check(controls["inputs"]==PINS and controls["stage"]==84 and len(controls["records"])==120
          and set(controls["records"])==set(controls["case_sha256"]),"control coverage")
    plan,lock = docs["plan"],docs["score_lock"]
    check(plan["images_sha256"]==PINS["images"] and plan["phy_manifest_sha256"]==PINS["phy"]
          and plan["analysis_plan_sha256"]==lock["analysis_plan_sha256"]==PINS["analysis_plan"]
          and lock["plan_sha256"]==PINS["plan"] and lock["threads"]==4,"plan ancestry")
    old = json.loads((Path(folder)/"stage81_plan.json").read_bytes())
    check(sha((Path(folder)/"stage81_plan.json").read_bytes())==plan["stage81_plan_sha256"],"prior plan")
    old_hashes = {v["image_sha256"] for v in old["cases"]}
    images = docs["images"]["rows"]
    new_hashes = {r["image_sha256"] for r in images}
    check(len(new_hashes)==len(images)==40 and len(old_hashes)==10 and not (new_hashes & old_hashes),
          "image overlap")
    channel = docs["phy"]
    check(channel["images_sha256"]==PINS["images"] and channel["phy_lock_sha256"]==PINS["phy_lock"] and
          all(channel[k]==v for k,v in docs["phy_lock"].items()),"channel lock")
    phy = {r["stem"]:r for r in channel["rows"]}
    check(len(phy)==len(channel["rows"])==80,"reception coverage")
    scores = {}
    for i,image in enumerate(images):
        check(image["image_index"]==i and image["label"]==i%10 and
              image["source_index"]==10*(i%10)+1+i//10, "rank and class")
        key = f"im{i:02d}_vq"
        scores[key] = score(controls["records"][key],controls["case_sha256"][key],
                            key,"vq_only",[],image,image["ids_sha256"],0)
        for db in SNRS:
            stem = f"im{i:02d}_db{db}"
            r = phy[stem]
            check(r["image_sha256"]==image["image_sha256"] and r["tx_sha256"]==image["ids_sha256"] and
                  r["symbols"]==1664 and (r["image_index"],r["snr_db"])==(i,db), "frame "+stem)
            key = stem+"_direct"
            scores[key] = score(controls["records"][key],controls["case_sha256"][key],key,
                            "direct",[r["phy_sha256"]],image,r["rx_sha256"],int(bits(r["before_bits"]).sum()))
    check(set(scores)==set(controls["records"]),"missing controls")
    return dict(docs=docs,phy=phy,images=images,controls=controls,controls_sha256=pin,scores=scores)


def analyze(packet):
    scores = packet["scores"]
    vq = np.array([scores[f"im{i:02d}_vq"] for i in range(40)])
    sample,groups = draws(),{}
    for s in SNRS:
        direct = np.array([scores[f"im{i:02d}_db{s}_direct"] for i in range(40)])
        rows = [packet["phy"][f"im{i:02d}_db{s}"] for i in range(40)]
        totals = {k:sum(r[k] for r in rows) for k in ("symbols","before","crc_masked","oracle_masked","crc_missed")}
        totals["crc_only_packets"] = sum(int((bits(r["crc_bits"])&~bits(r["oracle_bits"])).sum())//4 for r in rows)
        check(totals["before"]==int(direct[:,0].sum()*256),"direct count")
        groups[str(s)] = dict(direct=labelled(direct.mean(axis=0)),link=totals,
                               direct_minus_vq=paired(direct-vq,sample))
    return dict(stage=84,images=40,classes=10,physical_receptions=80,verified_control_scores=120,
                controls_sha256=packet["controls_sha256"],vq_only=labelled(vq.mean(axis=0)),by_snr=groups)


def report(summary):
    lines = ["# TokCom 新增 40 张开发图的传输与解码基线", "",
             "本批从同一开发划分中每类取 4 张图，排除前一轮的 10 张。"
             "40 张都在无信道条件下经作者 VQGAN 编码后解码，再分别在 6 和 8 dB 传输一次。"
             "这 120 份输出构成后续生成结果的对照。", "",
             "| 条件 | 残余 TER ↓ | PSNR ↑ (dB) | LPIPS ↓ | CLIP ↑ |","|---|---:|---:|---:|---:|"]
    for title,g in [("仅 VQGAN",summary["vq_only"])]+[(s+" dB 直接解码",r["direct"]) for s,r in summary["by_snr"].items()]:
        t,p,l,c = (g[k] for k in NAMES)
        lines.append(f"| {title} | {t:.3%} | {p:.3f} | {l:.5f} | {c:.5f} |")
    lines += ["", "## 接收端会重建多少位置", "",
              "每档各有 2,560 个包、10,240 个 ID。CRC 选中的整包里可能含有正确的 ID。"
              "最后一列统计 CRC 选中但四个负载 ID 都正确的包，校验位本身仍可能出错。", "",
              "| 信噪比 | 错 ID | CRC 覆盖位置 | 真值错包覆盖位置 | CRC 未覆盖的错 ID | 负载无错仍选中的包 |",
              "|---|---:|---:|---:|---:|---:|"]
    for s,r in summary["by_snr"].items():
        a = r["link"]
        lines.append(f"| {s} dB | {a['before']} | {a['crc_masked']} | {a['oracle_masked']} | {a['crc_missed']} | {a['crc_only_packets']} |")
    lines += ["", "## 传输引入的额外差异", "",
              "下表以接收后直接解码减去仅 VQGAN。每次按类别分别对原图重采样，保持每类 4 张，"
              "两档信噪比和全部输出沿用同一组抽样索引。20,000 次配对抽样，种子 8406，区间为逐项 95% 百分位区间。","",
              "| 信噪比 | PSNR (dB) | LPIPS | CLIP |","|---|---:|---:|---:|"]
    for s,r in summary["by_snr"].items():
        def cell(k):
            x = r["direct_minus_vq"][k]
            return "{:+.5f} [{:+.5f}, {:+.5f}]".format(x["mean"],*x["ci95"])
        lines.append(f"| {s} dB | "+" | ".join(cell(k) for k in NAMES[1:])+" |")
    lines += ["", "## 信道与预算", "",
              "每帧含 256 个 10 位 ID。每 4 个 ID 加 11 位 CRC，卷积编码后 102 位，补齐 2 位，"
              "使用 16-QAM 的 26 个符号。每帧 64 包、1,664 个前向符号，80 帧共 133,120 个。"
              "重复解码与三个生成种子共享接收数据。未计类别、报头或反馈开销，也未发生重传。", "",
              "以固定噪声种子运行 NumPy 实现的 AWGN 仿真，随后独立运行原 TensorFlow 2.15.1、Sionna 0.19.2。"
              "两种实现对全部 80 帧中的 20,480 个接收 ID、CRC 掩码和真值掩码逐位置一致。" 
              "图像源为 Imagenette 开发划分。两批图的文件不重复，上游预训练数据可能存在重叠。"
              "每图每档只有一次接收，无法单独估计同一张图的信道波动。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=DEFAULT)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    result=analyze(verify(a.evidence))
    if a.write:
        write_once(a.evidence/"stage84_baseline.json",result)
    expected,_=read(a.evidence,"baseline")
    check(expected==result,"baseline summary")
    if a.out:
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/"TokCom_stage84_baseline.md").write_bytes(report(result).encode("utf8"))
    print("Verified 40 VQ controls and 80 direct scores on disjoint images")
