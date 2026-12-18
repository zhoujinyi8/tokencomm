# Test execution

Install `requirements-ci.txt`, then run `pytest -m "not integration"` for the clean-checkout unit suite used by GitHub Actions. The `integration` marker identifies the exact tests that require local experiment datasets, checkpoints, generated features, or frozen artifact identities. Their assertions are retained.

After restoring those assets and their original implementation identities, run `pytest -m integration` for the artifact suite, or `pytest` for both suites. An asset-dependent test is not considered passed by the unit job. The historical Stage19 implementation hash mismatch observed on a clean checkout must still be resolved or explained when restoring that frozen experiment; expected protocol hashes were not rewritten here.

The ContextMaskGITv4 gradient and state round-trip test uses synthetic inputs and runs in the unit job. Only its checkpoint warm-start test requires the local Stage15 checkpoint.

`scheduled_reproduction/` is a versioned experiment snapshot with separate data, weights, locks and execution instructions. Its historical scripts are excluded from root lint and test discovery. The snapshot verifier checks byte hashes and Python syntax without importing heavy models. Frozen holdout output audits and model evaluation are recorded separately in that folder's evidence and reports.

The separate `Verify reproduction protocol contracts` step imports nine lightweight check modules from that snapshot and calls their `verify()` functions. It checks eight stopping-rule/noise/accounting cases, six ARQ endpoint cases, six matched-neural cases, eight Cheng container cases, six byte-packet ledger cases, nine ImageNet100 manifest/file-identity cases, nine complete-grid rate-selection cases, eight byte/variable-packet transport cases, and eleven received-image erasure/coverage cases. These 71 checks supplement the root pytest count. They do not load weights, write experiment receipts, or run a channel/model. Synthetic manifest fixtures are not dataset evidence. Rate-window acceptance is development calibration and cannot establish paper dataset/checkpoint provenance. Conditional decoded-image means must not be reported as full-cohort quality when erasures are present; model setup failures are distinct from channel decoding erasures.

The native rANS/CDF checks, actual Cheng coding, fresh-process decoding and gradient/rate pilots require local source builds, checkpoints and image assets; their separately audited receipts do not turn the 11 deselected asset integration tests into passing tests.

Stages 69–75 extend the 71 checks above with 9 packet replay checks, 10 receiver checks and 23 unittest cases (5 policy comparisons, 7 frame checks, 5 perceptual checks and 6 statistical or token-definition checks). All 113 checks are independent of root pytest. The subsequent evidence replay recomputes all 20 paired contrasts and uncertainty intervals from the published stage47 image means and stage75 class coordinates. It cannot verify the underlying withheld images or local neural inference.

Stage 79 adds 18 lightweight unit checks plus a paired replay of 60 development generations from published scores and position indicators. This requires no weights. The full panel includes the first 60 once. Repeated seeds are not independent images.

Stage 80 adds 10 lightweight unit checks plus a paired replay of 300 development generations from published scores and position indicators. This requires no weights. The full panel includes the first 60 once. Repeated seeds are not independent images.

Stage 81 adds 28 pure checks, a replay of all 300 archived receptions, and a byte comparison for the regenerated report and figure. This single-seed replay uses stage62 scores. It does not count as new generation or as evidence of a finished three-seed ablation.

The trial 1 subset adds ten checks for paired class changes, crossed seed consistency and image-level uncertainty. It replays 60 matched pairs, 20 historical controls and two placeholder records. Only the local run uses the weights. Total protocol tests across all stages: 179.

Four additional planning tests cover partial, complete and malformed resume grids, bringing the protocol total to 183. The overlap replay excludes trial 1 from historical comparisons, while retaining the original ten image clusters.

The two-trial stage81 replay adds 45 focused tests for the 228 total protocol checks. It rebuilds 120 matched pairs from 40 stored receptions, audits controls and token transitions and checks byte-identical report, SVG and CSV exports. The ten image clusters are retained during resampling.

The unanimous receiver supplement adds 15 tests for a total of 243 protocol checks. CI audits its 80 saved score rows and reruns the paired statistics using the same 10 images. It byte-compares the reconstructed supplement. Neural image scoring itself requires the local weights and raw inputs.

The completed stage81 replay adds 45 tests to the 243 earlier protocol checks. It recomputes the complete paired panel and the separate later-reception vote study, including four byte-comparisons. All previous partial releases remain reproducible.

Stage82 checks the sender-informed packet mask independently from the receiver-CRC run. It reconstructs both methods and the paired estimates for every coordinate. Neural decoding itself still requires the original models and data.

Stage83 checks 1,200 score receipts, the full paired factorial comparison, and the independent small-sample arithmetic. CI compares both regenerated stage83 reports byte for byte.

Stage 84 adds a 40-image development panel. CPU inference and the independent Sionna and NumPy channel comparison ran locally. CI checks the image identities, channel accounting, replay records, 120 control score hashes, stratified image resampling and a byte-identical report.

Stage 84 full replay checks all planned generation and scoring records. It reconstructs per-position equality across the four candidate paths, verifies unanimous selection, and rebuilds both CSVs, the SVG and the report. All intervals resample images within the ten fixed classes. Stage 85 checks 320 more direct receptions and scores. CI reconstructs the five-trial panel with 400 rows and byte-compares two more artifacts. CI replays evidence without model weights or image data. The Stage 86 runner and scorer have separate synthetic tests. The follow-up grid declares future work and contributes no measurements here.

Stage 86 includes a fixed interim checkpoint of 20 images from all ten classes. The replay checks 240 generation receipts and 80 unanimous outputs including their score digests. Additional tests cover paired uncertainty estimates and reporting. No partial trial effect is inferred.

Stage 86 also checks the 30-image checkpoint with 360 generations, 120 derived votes and 480 score receipts. CI rebuilds the prior 20-image checkpoint and checks its exact bytes. Both checkpoints contain the same first 20 images.

Stage 86 verifies the first follow-up draw with 640 new score receipts, including the CRC decisions, three-seed votes, generation hashes and label probes. CI replays the paired image bootstrap and checks the exact bytes of the regenerated Markdown, SVG, CSV and offline HTML. A separate CSV implementation checks the stratified intervals, seed effects and paired changes from trial zero. The 40-image panel must reproduce both earlier checkpoints byte for byte.

The first 20 development images in follow-up trial 2 add 240 generation records and 80 votes. CI verifies all 320 scores and pins the exact checkpoint. The trial 1 estimates remain unchanged.

Stage 86 verifies follow-up trials 1 through 2 with 1280 follow-up score receipts, including the CRC decisions, three-seed votes, generation hashes and label probes. CI replays the paired image bootstrap and checks the exact bytes of the regenerated Markdown, SVG, CSV and offline HTML. A separate CSV implementation checks the stratified intervals, seed effects and paired changes from trial zero. The CRC table reconciles corrected and spoiled token IDs with residual TER. CI checks the two undetected errors in draw 2 and the earlier subset digests.

Stage 86 verifies follow-up trials 1 through 3 with 1920 follow-up score receipts, including the CRC decisions, three-seed votes, generation hashes and label probes. CI replays the paired image bootstrap and checks the exact bytes of the regenerated Markdown, SVG, CSV and offline HTML. A separate CSV implementation checks the stratified intervals, seed effects and paired changes from trial zero. The CRC table reconciles corrected and spoiled token IDs with residual TER. CI checks the two undetected errors in draw 2 and the earlier subset digests.

The mask audit verifies 25,600 packets on the same 400 frames as the direct controls. CI compares the Markdown and CSV bytes and runs six mask tests and twelve synthetic audit tests. Source verification of the original notebook is a local step.

Stage 86 verifies follow-up trials 1 through 4 with 2560 follow-up score receipts, including the CRC decisions, three-seed votes, generation hashes and label probes. CI replays the paired image bootstrap and checks the exact bytes of the regenerated Markdown, SVG, CSV and offline HTML. A separate CSV implementation checks the stratified intervals, seed effects and paired changes from trial zero. The CRC table reconciles corrected and spoiled token IDs with residual TER. CI checks the two undetected errors in draw 2 and the earlier subset digests. The final audit reconstructs the 1,920 generation digests for all four follow-up draws and checks the 640 derived votes separately.
