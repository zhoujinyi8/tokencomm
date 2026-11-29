"""Render scoped receiver outcomes, replication findings and explicit header-protocol sensitivity."""
import base64,hashlib,json,zipfile
from pathlib import Path
from datetime import datetime,timezone
import markdown
from plot_stage67_endpoints import plot
r=Path(__file__).resolve().parent;run=r/'runs';out=r.parents[2]/'outputs';out.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
s=read('stage67_session_audit.json');assert s['all_checks_passed'] and s['outcome_rows']==300 and s['replay_jobs']==52
assert s['script_sha256']==sha(r/'audit_stage67_session.py')
for n,h in s['source_receipt_sha256'].items():assert sha(run/n)==h
replay=read('stage67_replication_audit.json');metadata=read('stage67_metadata_audit.json');header=read('stage67_header_arq_summary.json');base=read('stage67_endpoint_plan.json')
prefix='TokCom_阶段67单发接收端与报头敏感性_2026-11-29';figures=plot(r,out,prefix)
fmt=lambda v:'—' if v is None else f'{v:.6f}'
table=['| SNR/dB | 有效输出/50 | 擦除/50 | 成功帧条件PSNR/dB | 成功帧条件LPIPS | 成功帧条件CLIP | 全组质量均值 |',
       '|---:|---:|---:|---:|---:|---:|---|']
for snr,g in s['per_snr'].items():
    m=g['conditional_decoded_means'] or {}
    table.append(f"| {snr} | {g['decoded_frames']} | {g['erasure_frames']} | {fmt(m.get('psnr_decoded'))} | {fmt(m.get('lpips_normalized'))} | {fmt(m.get('clip_clipped'))} | 不计算（存在擦除） |")
stable=s['replay_outcome_changes']==0 and s['replay_pixel_changes']==0
replication_text=('同一输入、固定4线程和检查点在独立进程重放时，状态与有效像素摘要均通过一致性核对。' if stable else
    '**受损码流跨进程复现性门槛未通过。** 同一受损输入在独立进程中的结果不一致。因此，下列质量值只记录首轮成功子集观察，不能作为稳定的论文基线或据此作模型优劣结论。没有放宽像素一致性门槛，也没有筛掉不一致案例。')
metadata_table=['| 图索引 | SNR/dB | 原始接收端结果 | 报头错误bit | 正文错误bit | 完美元数据后结果 | 个案PSNR/dB |',
                '|---:|---:|---|---:|---:|---|---:|']
for v in metadata['rows']:
    metadata_table.append(f"| {v['image_index']} | {v['snr_db']} | {v['primary_outcome']} | {v['header_bit_errors']} | {v['entropy_payload_bit_errors']} | {v['metadata_outcome']} | {fmt(v.get('metadata_psnr'))} |")
header_table=['| SNR/dB | 单发平均前向符号 | 仅报头CRC重传平均前向符号 | 全部CRC重传平均前向符号 | 报头正确/50 | 完整容器正确/50 |',
              '|---:|---:|---:|---:|---:|---:|']
for snr,v in header['per_snr'].items():header_table.append(f"| {snr} | {v['mean_single_pass_qam_symbols']:.2f} | {v['mean_forward_qam_symbols']:.2f} | {v['mean_full_crc_qam_symbols']:.2f} | {v['header_exact_frames']} | {v['container_exact_frames']} |")
report=out/(prefix+'.md')
report.write_text(f'''# 阶段67：单发Cheng接收端、跨进程重放与报头敏感性

记录时间：{datetime.now(timezone.utc).isoformat()}。自动化30本轮沿用阶段66冻结检查点及300帧传输记录，未重新训练、模拟新信道或在100张留出图上调参。

## 完成范围与关键结论

300帧单发接收端结果已完整分类：**{s['decoded_outcomes']}帧有有效图像输出，{s['erasure_outcomes']}帧擦除**。其中8帧字节完全一致，引用已审计的干净图像指标；50个格式/几何合格但正文受损的码流逐个作原生解码，另加2个干净正对照，共52个原生作业。两项正对照与原干净像素摘要相同。

预先固定接收端规则：报头格式、长度、模型/质量、256×256尺寸或4×4潜变量几何不合格，记录擦除；原生异常、超时或无有效有限像素同样记录擦除。失败帧保留在每个SNR的50帧分母中，**不给失败帧填黑图、零分或干净指标**。成功子集均值按成功接收帧计算，不是全组性能。

{replication_text}

## 完整首轮观察

同一十张旧开发图、每图五次接收，在6、6.5、7、7.5、8、9dB各50帧。全部52个原生作业与300条端点记录经过字节回放、形状、像素摘要和PSNR核对；有效图像使用冻结的归一化LPIPS、ViT-B/32 CLIP规范。以下不同SNR的成功子集不同，不能把条件均值当作同一完整图像集合上的质量曲线。

{chr(10).join(table)}

![接收覆盖与擦除]({prefix}_接收覆盖与擦除.svg)

![一次观察的成功子集质量]({prefix}_成功子集条件质量.svg)

242帧因本工程CH65报头格式/几何失败，另有9帧原生解码没有有效像素。前者体现报头传输假设，不能全部归因于Cheng压缩网络。49个有效输出也不代表49个正确容器：正确与否仍以已有传输审计的字节一致性另记。首轮完整逐帧数据在 `stage67_endpoint_audit.json`，不隐藏失败。

## 独立进程重放

在查看本轮原生输出前登记全部52个输入的重放计划，不按质量筛选；因启动性能问题，执行方式改为独立初始化模型进程内依次解码，原计划与执行覆盖记录都保留。每个输入仍在第二个独立模型进程中重放，固定同一检查点、上游解码方法及4解码线程；模型状态在每帧后逐张量检查不变。

52项重放中，状态改变 **{s['replay_outcome_changes']}** 项；在两轮都产生有效像素的项目中，像素摘要完全一致 **{s['exact_pixel_replays']}** 项、不一致 **{s['replay_pixel_changes']}** 项。两个干净正对照在两轮均完全一致。更换状态或像素不一致的个案保留原记录，未通过改变阈值来“验收”。

不一致的根因仍需单独定位，尚不能仅凭这一现象归因为某一个C++或浮点实现问题。后续应在独立后端版本中检查码流耗尽/边界及数值执行路径；保持当前上游二进制、权重和全部原结果作为对照。

事后机制诊断另取图0/trial0/9dB受损输入与同图的完整码流对照：在保留原熵流前缀全部接收字节的前提下，比较原样、每个流追加8192个零字节、追加8192个0x55字节。完整码流三种输出摘要一致；受损码流三种输出摘要均不同。此合成尾部仅作调试扰动，不是物理接收数据或纠错策略，也未改写主结果。它支持优先排查码流耗尽/边界处理，但尚不是唯一根因证明或修复验收。详见 `stage67_tail_audit.json`。

## 报头假设：12个固定坐标敏感性诊断

另立计划，固定图0和图9、trial0、全部六个SNR，共12个坐标。只把接收容器前34字节替换为正确元数据，**接收熵流正文逐字节保持不变**。原始端点在这12帧中有{metadata['primary_decoded_frames']}帧输出；完美元数据假设下有{metadata['metadata_decoded_frames']}帧输出。但有输出不代表正确、高质量或可稳定复现。

{chr(10).join(metadata_table)}

这是一项显式的完美元数据反事实，不是免费纠错协议；该元数据的可靠传送及空口成本尚未确定。尤其，当报头本就正确时，输入未变化而出现的像素差异应视为重放问题，不能解释为修复报头的收益。该诊断不改写主实验，也不作为论文质量曲线。

## 计入前向成本的仅报头CRC重传账本

再单独登记工程策略：34字节报头覆盖前7个5字节包；这7个包采用接收端首次CRC通过即停止、最多32次，其他包仅保留第一次接收。第7包同时保护1字节正文，已明确记录。复用已有逐包/逐次物理轨迹，不新增信道仿真，不用发送端真值替接收端停止。

{chr(10).join(header_table)}

300帧的报头在本次样本中均正确，已独立按首次CRC通过规则和整数账本复核。**尚未对这项新策略运行图像解码**，所以“报头可解析”不是“图像恢复正确”或“同质量更省资源”的结论。上表只含前向数据符号，反馈按逻辑事件另记，实际ACK/NACK、包控制、检查点共享和CMI空口开销仍未计全。下一阶段可在明确完整协议后，用这些冻结输入评估端点。

## 运行修正与历史保护

最初两个子进程在初始化完成前触及合并的60秒时限，没有原生解码结果，按基础设施失败保留，没有计入信道擦除。随后保留原科学计划、源码和失败尝试，单列运行覆盖：启动上限300秒，模型就绪后每帧解码仍为60秒。测得逐进程导入/构造约50秒；改为隔离进程内复用已校验模型，异常后重启。初始化使用1线程，但进入解码前固定4线程；所有检查点张量在载入和每帧后逐个检查相等，未训练模型或改变上游解码算法。

原主实验及阶段65/66等共{s['historical_artifacts_unchanged']}份历史证据摘要保持一致；阶段66完整300帧传输、CRC端点和100图留出集结果不改写。本轮新增11项纯协议检查，与此前60项合计71项加入CI；模型/资产运行单独审计，不把CI未执行的11项集成测试列为通过。

本轮只读检查作者仓库仍为0422ed32dcde3347e0bb6697f343f7a9ff7b3214，公开问题#1仍无评论，未向作者发送消息。[论文第VI节](https://arxiv.org/html/2502.12096v5#S6)所需的百类图像身份、精确Cheng变体/微调配方及完整控制协议仍未确认。

## 文件与下一步

代码、冻结计划、审计、逐帧标量和统计图随Git快照发布；本地证据包另含接收码流、原生像素与重放证据，不上传权重、原始图像或原生编译产物。HTML阅读版内嵌图表；固定图0/trial0的灰色诊断面板仅表示没有输出图像，绝非度量输入或黑图回退策略。

下一步优先定位受损码流的跨进程差异，注册独立解码边界策略并验证干净码流不变；再为仅报头重传等协议补图像端点和完整反馈账本。不得把完美元数据反事实或成功子集均值代替论文结果。**论文完整复现尚未完成。**
''',encoding='utf-8')
body=markdown.markdown(report.read_text(encoding='utf-8'),extensions=['tables','fenced_code'])
for figure in figures:
    if figure.suffix=='.svg':body=body.replace('src="'+figure.name+'"','src="data:image/svg+xml;base64,'+base64.b64encode(figure.read_bytes()).decode('ascii')+'"')
diagnostic=next(p for p in figures if p.name.endswith('_固定坐标诊断.png'))
body+='<h2>固定坐标的本地诊断</h2><img alt="原图、有效接收图和无图像擦除占位" src="data:image/png;base64,'+base64.b64encode(diagnostic.read_bytes()).decode('ascii')+'">'
html=out/(prefix+'.html');html.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TokCom阶段67接收端进度</title><style>body{max-width:1120px;margin:36px auto;padding:0 24px 60px;font:16px/1.8 "Microsoft YaHei",sans-serif;color:#243244;background:#fdfdfc}h1{font-size:30px;line-height:1.4}h2{font-size:23px;margin-top:36px;border-bottom:2px solid #d7e4e9;padding-bottom:8px}table{display:block;overflow-x:auto;border-collapse:collapse;font-size:14px;margin:20px 0;width:100%}th,td{padding:9px 12px;border:1px solid #dbe1e6;white-space:nowrap}th{background:#edf4f6}img{max-width:100%;height:auto}code{overflow-wrap:anywhere;background:#f0f3f5;padding:2px 4px;font-size:13px}a{color:#126f98}</style><main>'+body+'</main></html>',encoding='utf-8')
sources=set(r.glob('*stage67*.py'))|{r/n for n in ('cheng_endpoint_policy.py','test_cheng_endpoint_policy.py','cheng_runtime.py','cheng_stream_container.py','cheng_byte_transport.py')}
entries={'code/'+p.name:p.read_bytes() for p in sorted(sources)}
for n in list(s['source_receipt_sha256'])+['stage67_session_audit.json','stage67_header_arq_ledger.json']:entries['evidence/'+n]=(run/n).read_bytes()
entries['code/stage67_init_benchmark.py']=(run/'stage67_init_benchmark.py').read_bytes()
for n in base['historical_evidence_sha256']:entries['historical/'+n]=(run/n).read_bytes()
for folder in ('stage67_received','stage67_native','stage67_batch_replay','stage67_metadata','stage67_header_arq','stage67_endpoint_cases','stage67_interrupted_runtime','stage67_tail_probe'):
    for p in (run/folder).iterdir():
        if p.suffix in ('.json','.ch65','.npz','.log'):entries[folder+'/'+p.name]=p.read_bytes()
entries['reports/'+report.name]=report.read_bytes();entries['reports/'+html.name]=html.read_bytes()
for p in figures:entries['reports/'+p.name]=p.read_bytes()
manifest={n:hashlib.sha256(data).hexdigest() for n,data in entries.items()};entries['SHA256.json']=json.dumps(manifest,indent=2).encode()
archive=out/(prefix+'_代码与证据.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for n,data in entries.items():z.writestr(n,data)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
print(json.dumps(dict(report=str(report),html=str(html),archive=str(archive),archive_sha256=sha(archive),entries=len(entries),archive_bytes=archive.stat().st_size)))
