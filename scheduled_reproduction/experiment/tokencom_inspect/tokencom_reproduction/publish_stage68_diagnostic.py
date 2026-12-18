"""Package verified entropy diagnostics; explicitly retain the missing-checkpoint gate."""
import hashlib,json,shutil,py_compile
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;run=r/'runs';checkout=r.parents[1]/'tokencomm_github_sync';snapshot=checkout/'scheduled_reproduction'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
corpus=read('stage68_entropy_corpus_v2.json');contracts=read('stage68_native_contracts.json');plan=read('stage68_boundary_plan.json');build=read('stage68_native_build.json')
assert corpus['all_checks_passed'] and len(corpus['rows'])==1000 and contracts['passed']==8
assert corpus['source_sha256']==sha(r/'compare_stage68_entropy_backends_v2.py')
for path,h in plan['historical_receipt_sha256'].items():assert sha(r/path)==h
for path,h in build['original_source_sha256'].items():assert sha(path)==h
for v in read('stage65_native_build.json')['extensions']:assert sha(v['output'])==v['binary_sha256']
assert sha(build['output'])==build['binary_sha256']
checkpoint=r/plan['checkpoint_path'];missing=not checkpoint.exists();assert missing
assert not list((run/'stage68_cases').glob('*.json'))
now=datetime.now(timezone.utc).isoformat()
v=dict(stage=68,recorded_utc=now,diagnostic_artifact_checks_passed=True,model_validation_complete=False,status='awaiting_exact_checkpoint',
 expected_checkpoint_path=plan['checkpoint_path'],expected_checkpoint_sha256=plan['checkpoint_sha256'],checkpoint_missing=True,
 native_contract_checks_passed=8,entropy_complete_cases=1000,entropy_truncation_rejections=2000,clean_image_checks_completed=0,clean_image_checks_planned=110,damaged_replay_inputs_planned=52,
 original_backend_unchanged=True,historical_receipts_unchanged=len(plan['historical_receipt_sha256']),original_reproducibility_gate_passed=False,
 first_corpus_attempt_complete=False,first_corpus_attempt_exit_code=1,first_corpus_attempt_note='Original 1/2/7-symbol corpus exited early after first progress line; no complete result and no root-cause claim. Separate v2 corpus uses 16+ symbols, both plans retained.',
 no_new_training=True,no_new_phy=True,no_holdout_reselection=True,full_paper_reproduction_complete=False)
(run/'stage68_session_status.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
report='''# 阶段68：独立边界诊断后端与权重缺失记录

更新日期：2026-12-03（北京时间）。本阶段完成原生熵编码诊断，模型级验证尚未完成；论文复现仍未完成。

独立编译 ans_bound68，在码流初始化、重归一化和 bypass 读取位置检查剩余字节，并为超过32位表示的 bypass 长度抛错。原始 CompressAI 源码、二进制均未覆盖。此诊断补丁不构成完整恶意输入安全性证明。

实际原生检查8项通过。固定种子的第二版熵编码语料包含1000组、每组16至1024个符号：原始和诊断后端编码字节一致，完整输入的符号解码一致；交替解码器实例也一致。删除最后一个32位字后，两个接口合计2000次解码请求全部被拒绝。第一版含极短序列的语料进程提前退出，没有完成结果；原始计划保留，原因尚未确定，不能只报告第二版通过。

模型启动第一次在后端身份断言处失败；CompressAI提前导入的别名需要显式绑定，已保存运行覆盖说明。第二次在加载权重之前失败：pretrained/cheng_rate_grid66/lambda_00015.pt 当前缺失。没有产生新的模型图像结果。回收站相关元数据检查未找到匹配副本。无新训练、无新物理信道模拟、无留出集重选。

需要恢复权重 SHA-256：9d06fe8d363b12b18916997469a3076858cab1c73a5d9e7edf00e9107d90c2d7。恢复后先核验哈希，按冻结计划完成110个干净码流的逐像素兼容性检查，全部通过后才允许两个独立进程各重放52个输入。不要重建或重新训练一个不同权重来替代这个身份。

第67阶段的原始受损码流复现性门槛继续保持失败：8个状态变化、18个像素变化。本阶段熵编码检查不能证明这些问题已修复，也不能替代图像兼容性门槛。CI的71项纯协议检查和本地8项原生检查分别统计。
'''
out=r.parents[2]/'outputs/TokCom_阶段68边界诊断与权重阻塞_2026-12-03.md';out.write_text(report,encoding='utf-8');shutil.copy2(out,snapshot/'reports'/out.name)
sources=['build_stage68_bounded_backend.py','run_stage68_boundary_diagnostic.py','prepare_stage68_runtime_overlay.py','run_stage68_boundary_diagnostic_v2.py','audit_stage68_boundary_diagnostic.py','test_stage68_native_bounds.py','compare_stage68_entropy_backends.py','compare_stage68_entropy_backends_v2.py','locate_stage68_checkpoint.py','publish_stage68_diagnostic.py']
code=snapshot/'experiment/tokencom_inspect/tokencom_reproduction'
for name in sources:py_compile.compile(str(r/name),doraise=True);shutil.copy2(r/name,code/name)
for path in run.glob('stage68_*.json'):
    if path.stat().st_size<5_000_000:shutil.copy2(path,snapshot/'evidence'/path.name)
readme=snapshot/'README.md';text=readme.read_text(encoding='utf-8');marker='\n## Boundary diagnostic and missing checkpoint (stage 68)\n'
if marker not in text:readme.write_text(text+marker+'\nA separately named native diagnostic backend passes 8 local native checks and a 1000-case complete entropy compatibility corpus with 2000 truncated-input rejections. The incomplete first tiny-sequence corpus and both startup failures remain documented. Model compatibility is NOT established: the exact stage66 checkpoint is missing. Zero of 110 planned clean-image checks have completed; damaged-input replay is gated on all clean checks passing. The stage67 scientific reproducibility gate remains failed. No training, PHY simulation or holdout selection was performed. See stage68 session status and report. Full paper reproduction remains incomplete.\n',encoding='utf-8')
manifest={p.relative_to(snapshot).as_posix():sha(p) for p in snapshot.rglob('*') if p.is_file() and p.name!='SNAPSHOT_SHA256.json'}
(snapshot/'SNAPSHOT_SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(v,indent=2));print('Verified snapshot files',len(manifest))
