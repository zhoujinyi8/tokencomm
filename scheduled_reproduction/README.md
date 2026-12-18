# Scheduled TokCom reproduction

## Stage 87 · 2 complete follow-up draws at 6 and 8 dB

[Paired results](reports/TokCom_stage87_n2_results.md) · [Figure](reports/TokCom_stage87_n2_results.svg) · [Direct comparison](reports/TokCom_stage87_n2_direct.md) · [CSV](reports/TokCom_stage87_n2_pairs.csv) · [Plan](evidence/stage87_analysis_plan.json)

The offline arm identifies damaged packets with transmitter knowledge. Both arms use the same received token sequence, true label, generator parameters and three model seeds. For these 40 development images, 160 paired frames yield 480 new generations matched to 480 existing CRC controls. Lower normalized LPIPS is better. Pointwise 95% intervals use 20,000 stratified image resamples. Interim looks and multiple comparisons are unadjusted. The initial reception stays outside the main estimate. This diagnostic does not measure an implementable receiver without side information.

| SNR | CRC LPIPS | Offline LPIPS | Offline − CRC | Images improved |
|---|---:|---:|---:|---:|
| 6 dB | 0.37200 | 0.29751 | -0.07449 [-0.08286, -0.06610] | 40/40 |
| 8 dB | 0.23265 | 0.20963 | -0.02302 [-0.02619, -0.01994] | 40/40 |

The direct-decoding comparison is exploratory. The existing 1,664-symbol frames are kept fixed. Labels, feedback and the cost of identifying true packet damage are excluded. Earlier controls and design checks remain available below.

[Within-frame seed consistency](reports/TokCom_stage87_n2_seeds.md) · [Seed-level differences](reports/TokCom_stage87_n2_seeds.csv)

## Stage 87 · Sensitivity to model seeds on the first follow-up draw

[Per-frame diagnostic](reports/TokCom_stage87_n1_seeds.md) · [Seed differences](reports/TokCom_stage87_n1_seeds.csv) · [Main results](reports/TokCom_stage87_n1_results.md)

At 6 and 8 dB, respectively, the offline approach improved mean LPIPS relative to CRC on 39/40 and 40/40 images. Requiring all three model seeds to improve on the same received frame reduces these counts to 37/40 and 34/40. Against direct decoding, all three seeds improved on 21/40 and 19/40 frames. These are exploratory same-frame comparisons.

## Stage 87 · 1 complete follow-up draw at 6 and 8 dB

[Paired results](reports/TokCom_stage87_n1_results.md) · [Figure](reports/TokCom_stage87_n1_results.svg) · [Direct comparison](reports/TokCom_stage87_n1_direct.md) · [CSV](reports/TokCom_stage87_n1_pairs.csv) · [Plan](evidence/stage87_analysis_plan.json)

The offline arm identifies damaged packets with transmitter knowledge. Both arms use the same received token sequence, true label, generator parameters and three model seeds. For these 40 development images, 80 paired frames yield 240 new generations matched to 240 existing CRC controls. Lower normalized LPIPS is better. Pointwise 95% intervals use 20,000 stratified image resamples. Interim looks and multiple comparisons are unadjusted. The initial reception stays outside the main estimate. This diagnostic does not measure an implementable receiver without side information.

| SNR | CRC LPIPS | Offline LPIPS | Offline − CRC | Images improved |
|---|---:|---:|---:|---:|
| 6 dB | 0.36821 | 0.29964 | -0.06857 [-0.08073, -0.05690] | 39/40 |
| 8 dB | 0.23257 | 0.20827 | -0.02430 [-0.02783, -0.02061] | 40/40 |

The direct-decoding comparison is exploratory. The existing 1,664-symbol frames are kept fixed. Labels, feedback and the cost of identifying true packet damage are excluded. Earlier controls and design checks remain available below.

## TokCom channel layout comparison at 6 and 8 dB

[Layout report](reports/TokCom_stage87_layout.md) · [Protocol comparison](reports/TokCom_stage87_protocol.md) · [Cross-check](evidence/stage87_layout_crosscheck.json)

Four layouts use the same 400 reception coordinates. This adds 1,200 channel calculations with no neural generations. The fixed-stride continuous mapping uses 1,632 symbols per frame, 32 fewer than the shuffled, packet-padded design used for the mask comparison. Across the four additional draws, the paired change in received token error rate is −0.259 percentage points at 6 dB and −0.007 at 8 dB. Both 95% intervals include zero.

The second NumPy decoder matched all 1,600 payloads. One CRC decision differed with double-precision path costs, affecting four mask positions in an 8 dB reference frame. The strict result remains recorded as a mismatch. Matching the original precision reproduced every decision. The public workflow validates the receipts, compares the 400 archived frames and rebuilds the report. Full channel replay requires stage84_tokens.npz.

The following matched-mask analysis holds the existing 1,664-symbol channel fixed. These channel variants are separate from the generated images.

## Stage 87 · 30-image interim subset of the first follow-up at 6 and 8 dB

[Paired results](reports/stage87_i30/TokCom_stage87_n1_results.md) · [Figure](reports/stage87_i30/TokCom_stage87_n1_results.svg) · [Direct comparison](reports/stage87_i30/TokCom_stage87_n1_direct.md) · [CSV](reports/stage87_i30/TokCom_stage87_n1_pairs.csv) · [Plan](evidence/stage87_analysis_plan.json)

The offline arm identifies damaged packets with transmitter knowledge. Both arms use the same received token sequence, true label, generator parameters and three model seeds. For these 30 development images, 60 paired frames yield 180 new generations matched to 180 existing CRC controls. Lower normalized LPIPS is better. Pointwise 95% intervals use 20,000 stratified image resamples. Interim looks and multiple comparisons are unadjusted. The initial reception stays outside the main estimate. This diagnostic does not measure an implementable receiver without side information.

| SNR | CRC LPIPS | Offline LPIPS | Offline − CRC | Images improved |
|---|---:|---:|---:|---:|
| 6 dB | 0.36850 | 0.29997 | -0.06853 [-0.07984, -0.05679] | 29/30 |
| 8 dB | 0.23456 | 0.21012 | -0.02444 [-0.02824, -0.02062] | 30/30 |

The direct-decoding comparison is exploratory. The existing 1,664-symbol frames are kept fixed. Labels, feedback and the cost of identifying true packet damage are excluded. Earlier controls and design checks remain available below.

## Stage 87 · 10-image interim subset of the first follow-up at 6 and 8 dB

[Paired results](reports/stage87_i10/TokCom_stage87_n1_results.md) · [Figure](reports/stage87_i10/TokCom_stage87_n1_results.svg) · [Direct comparison](reports/stage87_i10/TokCom_stage87_n1_direct.md) · [CSV](reports/stage87_i10/TokCom_stage87_n1_pairs.csv) · [Plan](evidence/stage87_analysis_plan.json)

The offline arm identifies damaged packets with transmitter knowledge. Both arms use the same received token sequence, true label, generator parameters and three model seeds. For these 10 development images, 20 paired frames yield 60 new generations matched to 60 existing CRC controls. Lower normalized LPIPS is better. With one image per class, the comparison is descriptive only. The initial reception stays outside the main estimate. This diagnostic does not measure an implementable receiver without side information.

| SNR | CRC LPIPS | Offline LPIPS | Offline − CRC | Images improved |
|---|---:|---:|---:|---:|
| 6 dB | 0.40683 | 0.32797 | -0.07886 | 9/10 |
| 8 dB | 0.25172 | 0.22476 | -0.02696 | 10/10 |

The direct-decoding comparison is exploratory. The existing 1,664-symbol frames are kept fixed. Labels, feedback and the cost of identifying true packet damage are excluded. Earlier controls and design checks remain available below.

## Stage 87 · Offline packet localization on the same 400 frames

[Design and counts](reports/TokCom_stage87_design.md) · [Matched controls](reports/TokCom_stage87_design.csv) · [Frozen plan](evidence/stage87_analysis_plan.json)

Hold image, class label, received IDs, model seed and sampling configuration fixed. Compare the CRC mask against the mask of packets containing at least one incorrect token. Only the latter uses transmitter knowledge. It is an offline diagnostic. The 1,200 supplied-label CRC controls can be reconstructed exactly from the published receipts. The same iteration rule predicts 14,769 sampling steps under the alternate mask, compared with 20,439 recorded CRC steps. These counts alone say nothing about image quality or elapsed time.

The design uses ten classes with four images each, 6 and 8 dB, five receptions per image and SNR, and three generation seeds per reception. Draws 1–4 form the main analysis. Draw 0 remains descriptive. Each stored frame uses 1,664 forward symbols. This contrast preserves the existing channel, including its per-packet padding. It does not measure the cost of class information or offline packet localization.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage87_design.py --evidence ../../../evidence --out rebuilt` to reconstruct the design. For model reruns copy the corresponding public evidence into `runs/`, rebuild the local control index with `python verify_stage87_design.py --evidence runs --out rebuilt --write-index`, and check `python run_stage87_masks.py --check-inputs`. Actual inference also requires the original model and channel archives.

## Stage 86 · Paired recovery at 6 and 8 dB, all follow-up draws

[Report](reports/TokCom_stage86_t4_results.md) · [Vector figure](reports/TokCom_stage86_t4_results.svg) · [Seed pairs](reports/TokCom_stage86_t4_pairs.csv) · [Offline interactive explorer](reports/TokCom_stage86_t4_explorer.html) · [Analysis plan](evidence/stage86_analysis_plan.json) · [CRC edits](reports/TokCom_stage86_t4_edits.md) · [Full audit](evidence/stage86_token_audit.json) · [CRC and actual packet damage](reports/TokCom_mask_gap.md)

**Complete five-draw panel.** Across the original draw and four follow-ups, 40 development images at two SNRs give 400 received frames. Each frame has three paired seeds and two label conditions. This gives 1,200 comparisons and 2,400 generations. The 800 unanimous decisions reuse those same predictions. The image count stays at 40.

The additional results cover 320 of the 320 follow-up receptions from Stage 85. Each frame is shared by three paired seeds and two class conditions, producing 1920 generations in 960 matched comparisons. All 640 unanimous decisions reuse those predictions. The panel still contains 40 images, four per class. True label delivery is excluded from the transmission budget.

CLIP changes below use follow-up trials 1 through 4 only. Pointwise 95% intervals resample images within each of ten fixed classes 20,000 times. Positive values favor the first method in each comparison.

| SNR | Full CRC, supplied minus dropped class | Full CRC with class minus direct | Unanimous with class minus direct |
|---|---|---|---|
| 6 dB | +0.06341 [+0.05096, +0.07634] | +0.00686 [-0.00914, +0.02337] | +0.00698 [+0.00373, +0.01029] |
| 8 dB | +0.01271 [+0.00897, +0.01659] | -0.01404 [-0.02004, -0.00793] | +0.00193 [+0.00072, +0.00322] |

Trial 0 is the previously observed draw. It remains separate from the new estimates and is included only in the descriptive pooled comparison. The CSV marks follow-up rows with `is_followup=1`. Direct and unanimous outputs repeat across seed rows. The experiment uses the development partition. The first two follow-up draws reproduce the earlier checkpoint records. The second contains two undetected token errors in one frame at 6 dB. All six generations and both votes retain these received IDs and count them in residual TER. See the CRC edits table for within-mask rates. The full audit can be replayed with `python verify_stage86_complete.py --evidence ../../../evidence`.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage86_panel.py --through-trial 4 --out rebuilt` and `python explore_stage86.py --through-trial 4 --out rebuilt`. Run `python verify_stage86_csv.py --evidence ../../../evidence --through-trial 4 --reports rebuilt` to recompute the primary contrasts and intervals directly from CSV without importing the analysis code. The public evidence supports verification of recorded outputs and score aggregation. Rerunning the models requires the source images and checkpoints.

## Stage 86 · CRC flags and actual packet damage at 6 and 8 dB

[Mask comparison](reports/TokCom_mask_gap.md) · [400 frames](reports/TokCom_mask_gap.csv) · [Latest complete generation results](reports/TokCom_stage86_t3_results.md) · [Verification code](experiment/tokencom_inspect/tokencom_reproduction/verify_tokcom_mask_gap.py)

The 40 development images already have five stored receptions at each SNR. The 400 frames below are counted once each. They cover all channel draws, including those with generation still pending.

| SNR | Packets | Both masks | CRC only | True damage only | Neither | Additional correct IDs selected by CRC, net |
|---|---:|---:|---:|---:|---:|---:|
| 6 dB | 12,800 | 5,157 | 2,264 | 1 | 5,378 | 9,054 |
| 8 dB | 12,800 | 952 | 1,428 | 0 | 10,420 | 5,712 |

The local demonstration notebook uses packet errors computed from transmitted and received IDs to select positions for recovery. That comparison needs the sender reference. Stage 86 only uses CRC at the receiver. The selected positions differ in all 400 frames. The counts measure mask selection before recovery and cannot establish how image quality would change under a different mask.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_tokcom_mask_gap.py --evidence ../../../evidence --out rebuilt`. The optional `--demo` argument checks the original local notebook separately. The notebook and neural model files are excluded. Tests for the complete generation audit use synthetic inputs until the fifth draw is available.

## Stage 86 · Paired recovery at 6 and 8 dB, interim results for 3 of 4 follow-up draws

[Report](reports/TokCom_stage86_t3_results.md) · [Vector figure](reports/TokCom_stage86_t3_results.svg) · [Seed pairs](reports/TokCom_stage86_t3_pairs.csv) · [Offline interactive explorer](reports/TokCom_stage86_t3_explorer.html) · [Analysis plan](evidence/stage86_analysis_plan.json) · [CRC edits](reports/TokCom_stage86_t3_edits.md)

The additional results cover 240 of the 320 follow-up receptions from Stage 85. Each frame is shared by three paired seeds and two class conditions, producing 1440 generations in 720 matched comparisons. All 480 unanimous decisions reuse those predictions. The panel still contains 40 images, four per class. True label delivery is excluded from the transmission budget.

CLIP changes below use follow-up trials 1 through 3 only. Pointwise 95% intervals resample images within each of ten fixed classes 20,000 times. Positive values favor the first method in each comparison.

| SNR | Full CRC, supplied minus dropped class | Full CRC with class minus direct | Unanimous with class minus direct |
|---|---|---|---|
| 6 dB | +0.06267 [+0.05015, +0.07573] | +0.00311 [-0.01308, +0.01986] | +0.00848 [+0.00480, +0.01220] |
| 8 dB | +0.01136 [+0.00747, +0.01536] | -0.01290 [-0.01853, -0.00691] | +0.00146 [+0.00016, +0.00287] |

Trial 0 is the previously observed draw. It remains separate from the new estimates and is included only in the descriptive pooled comparison. The CSV marks follow-up rows with `is_followup=1`. Direct and unanimous outputs repeat across seed rows. The experiment uses the development partition. The first two follow-up draws reproduce the earlier checkpoint records. The second contains two undetected token errors in one frame at 6 dB. All six generations and both votes retain these received IDs and count them in residual TER. See the CRC edits table for within-mask rates.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage86_panel.py --through-trial 3 --out rebuilt` and `python explore_stage86.py --through-trial 3 --out rebuilt`. Run `python verify_stage86_csv.py --evidence ../../../evidence --through-trial 3 --reports rebuilt` to recompute the primary contrasts and intervals directly from CSV without importing the analysis code. The public evidence supports verification of recorded outputs and score aggregation. Rerunning the models requires the source images and checkpoints.

## Stage 86 · Paired recovery at 6 and 8 dB, interim results for 2 of 4 follow-up draws

[Report](reports/TokCom_stage86_t2_results.md) · [Vector figure](reports/TokCom_stage86_t2_results.svg) · [Seed pairs](reports/TokCom_stage86_t2_pairs.csv) · [Offline interactive explorer](reports/TokCom_stage86_t2_explorer.html) · [Analysis plan](evidence/stage86_analysis_plan.json) · [CRC edits](reports/TokCom_stage86_t2_edits.md)

The additional results cover 160 of the 320 follow-up receptions from Stage 85. Each frame is shared by three paired seeds and two class conditions, producing 960 generations in 480 matched comparisons. All 320 unanimous decisions reuse those predictions. The panel still contains 40 images, four per class. True label delivery is excluded from the transmission budget.

CLIP changes below use follow-up trials 1 through 2 only. Pointwise 95% intervals resample images within each of ten fixed classes 20,000 times. Positive values favor the first method in each comparison.

| SNR | Full CRC, supplied minus dropped class | Full CRC with class minus direct | Unanimous with class minus direct |
|---|---|---|---|
| 6 dB | +0.06294 [+0.04981, +0.07670] | +0.00676 [-0.00875, +0.02233] | +0.00715 [+0.00329, +0.01129] |
| 8 dB | +0.01115 [+0.00706, +0.01537] | -0.01235 [-0.01862, -0.00569] | +0.00030 [-0.00122, +0.00205] |

Trial 0 is the previously observed draw. It remains separate from the new estimates and is included only in the descriptive pooled comparison. The CSV marks follow-up rows with `is_followup=1`. Direct and unanimous outputs repeat across seed rows. The experiment uses the development partition. The first two follow-up draws reproduce the earlier checkpoint records. The second contains two undetected token errors in one frame at 6 dB. All six generations and both votes retain these received IDs and count them in residual TER. See the CRC edits table for within-mask rates.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage86_panel.py --through-trial 2 --out rebuilt` and `python explore_stage86.py --through-trial 2 --out rebuilt`. Run `python verify_stage86_csv.py --evidence ../../../evidence --through-trial 2 --reports rebuilt` to recompute the primary contrasts and intervals directly from CSV without importing the analysis code. The public evidence supports verification of recorded outputs and score aggregation. Rerunning the models requires the source images and checkpoints.

## Stage 86 · Third reception, 20 of 40 images verified

[Third reception records](evidence/stage86_t2_i20_prefix.json) · [Second reception report](reports/TokCom_stage86_t1_results.md) · [Paired CSV](reports/TokCom_stage86_t1_pairs.csv) · [Analysis plan](evidence/stage86_analysis_plan.json)

Follow-up trial 2 now includes images 00–19 at 6 and 8 dB, with two images per class. Each of 40 frames has three model seeds under both class conditions. This adds 240 generations, 120 matched pairs, 80 unanimous outputs and 320 verified scores. Run `python verify_stage86_prefix.py --trial 2 --images 20` from `experiment/tokencom_inspect/tokencom_reproduction` to check the new records.

The results below still use the complete second reception alone. This midpoint is part of a separate channel draw on the same 40 images. It adds no new model seeds or images. The interim estimates will be updated when all 40 images in trial 2 are verified.

## Stage 86 · Paired recovery at 6 and 8 dB, interim results for 1 of 4 follow-up draws

[Report](reports/TokCom_stage86_t1_results.md) · [Vector figure](reports/TokCom_stage86_t1_results.svg) · [Seed pairs](reports/TokCom_stage86_t1_pairs.csv) · [Offline interactive explorer](reports/TokCom_stage86_t1_explorer.html) · [Analysis plan](evidence/stage86_analysis_plan.json)

The additional results cover 80 of the 320 follow-up receptions from Stage 85. Each frame is shared by three paired seeds and two class conditions, producing 480 generations in 240 matched comparisons. All 160 unanimous decisions reuse those predictions. The panel still contains 40 images, four per class. True label delivery is excluded from the transmission budget.

CLIP changes below use the first follow-up draw only. Pointwise 95% intervals resample images within each of ten fixed classes 20,000 times. Positive values favor the first method in each comparison.

| SNR | Full CRC, supplied minus dropped class | Full CRC with class minus direct | Unanimous with class minus direct |
|---|---|---|---|
| 6 dB | +0.06568 [+0.04746, +0.08492] | +0.01464 [-0.00273, +0.03251] | +0.00702 [+0.00001, +0.01525] |
| 8 dB | +0.00859 [+0.00375, +0.01379] | -0.01037 [-0.01821, -0.00236] | +0.00103 [-0.00127, +0.00361] |

Trial 0 is the previously observed draw. It remains separate from the new estimates and is included only in the descriptive pooled comparison. The CSV marks follow-up rows with `is_followup=1`. Direct and unanimous outputs repeat across seed rows. The experiment uses the development partition. The earlier 20- and 30-image checkpoints below are nested subsets of the first follow-up draw. The complete 40-image file reproduces each checkpoint byte for byte.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage86_panel.py --through-trial 1 --out rebuilt` and `python explore_stage86.py --through-trial 1 --out rebuilt`. Run `python verify_stage86_csv.py --evidence ../../../evidence --through-trial 1 --reports rebuilt` to recompute the primary contrasts and intervals directly from CSV without importing the analysis code. The public evidence supports verification of recorded outputs and score aggregation. Rerunning the models requires the source images and checkpoints.

## Stage 86 · Verified 30-image checkpoint at 6 and 8 dB

[30-image receipts](evidence/stage86_t1_i30_prefix.json) · [Continuity check](experiment/tokencom_inspect/tokencom_reproduction/verify_stage86_continuity.py) · [Analysis plan](evidence/stage86_analysis_plan.json)

The first follow-up channel draw now covers images 00–29, three from each of ten fixed development classes. The two SNRs give 60 receptions. Using the same three generation seeds under both class conditions gives 180 matched pairs and 360 generations. A further 120 unanimous decisions reuse those predictions, giving 480 scores in total.

This checkpoint includes the earlier 20 images. Rebuilding that subset from the 30-image file reproduces the earlier bytes, including generation provenance, decoded equality patterns, vote scores and score hashes. The 30-image SHA-256 is `f899b228e7fdce88960edbf7a4dd3eac3ebebaa9eb562f1bc2c9d62ef5fda25e`.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage86_continuity.py --images 30`. The public records support checking the paired outputs, votes and score provenance. Estimation for this channel draw waits for all 40 images.

## Stage 86 · Reproducible progress checkpoint for the first additional draw

[Predeclared follow-up](evidence/stage86_analysis_plan.json) · [Verified checkpoint](evidence/stage86_t1_i20_prefix.json) · [Replay code](experiment/tokencom_inspect/tokencom_reproduction/verify_stage86_prefix.py)

This checkpoint covers the first two images of each of the ten classes in the fixed development panel. At 6 and 8 dB there are 40 receptions, 3 generation seeds per reception and two class conditions. This yields 120 matched pairs, 240 individual generations and 80 derived unanimous decisions. The 320 new score receipts use the same direct controls as Stage 85. Trial 0 is excluded.

The fixed subset is an audit checkpoint only. Trial-level effect estimates require all 40 images. The scripts for the full analysis are included for reproducibility. To check just these saved records, run `python verify_stage86_prefix.py --trial 1 --images 20` from `experiment/tokencom_inspect/tokencom_reproduction`. No neural model, images or raw token IDs are required to verify these checks.

## Stage 84 · Complete paired class experiment and selective replacement

[Full report](reports/TokCom_stage84_results.md) · [Figure](reports/TokCom_stage84_results.svg) · [240 paired coordinates](reports/TokCom_stage84_240_pairs.csv) · [80 image and SNR rows](reports/TokCom_stage84_images.csv)

All 40 additional development images were tested at 6 and 8 dB on one reception each. The two CRC conditions share the same three generation seeds. This yields 480 model outputs in 240 pairs. A separate receiver intervention replaces an ID only when all three candidates agree inside the CRC mask. It contributes 160 derived outputs. Together with the 120 controls, the public replay reconciles 760 score records.

Mean CLIP changes for a supplied class relative to a dropped label were **+0.06395 [+0.04460, +0.08404]** at 6 dB and **+0.01076 [+0.00349, +0.01907]** at 8 dB. The intervals are pointwise 95% bootstrap intervals, sampling four images within each of the ten fixed classes. The two SNRs, methods and all three seeds stay paired. These results use the same development split as earlier work, with different images and fewer channel draws per image. Class delivery cost remains excluded.

Run `python verify_stage84_public.py` in `experiment/tokencom_inspect/tokencom_reproduction`, then `python report_stage84.py --out rebuilt` and `python plot_stage84.py --out rebuilt`. No image data or neural weights are needed to regenerate the four public artifacts.

## Stage 85 · Five direct receptions per image and SNR

[Direct report](reports/TokCom_stage85_direct.md) · [400 frame rows](reports/TokCom_stage85_400_frames.csv) · [Independent Sionna replay](evidence/stage85_sionna_check.json) · [Follow-up plan](evidence/stage86_analysis_plan.json)

An additional 320 receptions use fresh noise with the same image permutations. All 400 direct frames together contain 25,600 packets. The direct token error rates were 7,664/51,200 (14.969%) at 6 dB and 1,127/51,200 (2.201%) at 8 dB. One packet at 6 dB passed the CRC despite two wrong IDs. All 102,400 received IDs and both packet masks matched across the two implementations. The sample still contains 40 distinct images.

The added four draws per image and SNR have direct scores only. The three-seed generation comparison above uses the first reception. The [frozen follow-up grid](evidence/stage86_plan.json) specifies 1,920 additional model outputs on trials 1 through 4. They are excluded from these results. Run `python report_stage85.py --evidence ../../../evidence --out rebuilt` to reproduce the supplement.

## Stage 84 · Forty different development images and matched channel inputs

[Channel and VQGAN report](reports/TokCom_stage84_baseline.md) · [Analysis plan](evidence/stage84_analysis_plan.json) · [Sionna comparison](evidence/stage84_sionna_check.json)

The development extension takes four other images per class from the same validation split, excluding the ten original images. A fixed permutation and one AWGN transmission per image at 6 and 8 dB give 80 stored receptions. The 40 source-only VQGAN controls and 80 direct decodes are available for paired comparison. Each transmission uses 1,664 forward 16-QAM symbols before any overhead for class, headers or feedback.

Two local implementations agreed on all 20,480 received IDs and both packet masks. The public replay checks the receipts, raw metric summaries and packet layout. It does not redistribute the images, original IDs or model weights. Run `python verify_stage84_phy.py --evidence ../../../evidence --require-sionna` and `python verify_stage84_controls.py --out rebuilt` in `experiment/tokencom_inspect/tokencom_reproduction`. The analysis plan fixes the seeds and unanimous rule before model generation. Independent testing on unseen data remains open.

## Stage 83 · Joint effects of class information and packet masking at 6 and 8 dB

[Four-condition report](reports/TokCom_stage83_public.md) · [Paired figure](reports/TokCom_stage83_public.svg)

Stages 80–83 cover the same 300 coordinates across 10 development images, 5 stored reception trials, 2 SNRs and 3 generation seeds. The four conditions use either the receiver CRC or a sender-informed packet mask and either supply or withhold the class. Direct decoding provides one baseline per reception. The 1,200 scored generations share only 100 receptions.

The CLIP interaction is the class effect with the sender-informed mask minus the class effect with CRC. Its mean and image-paired 95% interval are **-0.03374 [-0.04791, -0.02012]** at 6 dB and **-0.00656 [-0.01048, -0.00204]** at 8 dB. The report checks each seed separately, omits each image in turn, and enumerates all 1,024 image sign flips as a sensitivity analysis with Holm adjustment across 14 CLIP comparisons. The reference mask needs the original transmitted IDs, flags whole packets of four IDs and can replace correct positions. Class transmission cost is omitted. Generalization to new images remains untested.

Inside `experiment/tokencom_inspect/tokencom_reproduction`, run `python verify_stage83_public.py` to rebuild all four conditions from the evidence, then `python report_stage83_public.py --out rebuilt` and `python plot_stage83_public.py --output rebuilt/TokCom_stage83_public.svg`. The public replay verifies scores and contrasts without redistributing raw images, weights or token arrays.

## Stage 82 · Matched packet mask control

[Packet-mask analysis](reports/TokCom_stage82_public.md) · [Paired figure](reports/TokCom_stage82_public.svg)

The same 300 coordinates were generated again with class conditioning disabled. This control uses transmitter knowledge to flag an entire four-token packet when any ID in it differs. Real receivers do not have this information. It isolates the mask effect on the same ten development images. CLIP differences, sender-informed packet mask minus receiver CRC, were **+0.06727 [+0.05610, +0.07901]** at 6 dB and **+0.01650 [+0.01210, +0.02096]** at 8 dB. No new channel sample, class information or model training is included.

Run `python verify_stage82_public.py` from `experiment/tokencom_inspect/tokencom_reproduction` to reconstruct the token comparisons and paired image intervals from the released evidence.

## Stage 81 · Complete matched class experiment at 6 and 8 dB

[Full report](reports/TokCom_stage81_trials01234.md) · [Paired effects](reports/TokCom_stage81_trials01234.svg) · [300 pairs](reports/TokCom_stage81_trials01234_300_pairs.csv) · [Follow-up on unanimous replacement](reports/TokCom_stage81_followup_234.md)

Both conditions now cover 10 development images × 2 SNRs × 5 saved reception trials × 3 fixed seeds. The 300 matched pairs use 100 distinct receptions. Earlier subsets are included once. All 25,600 reference-seed token IDs were reproduced in the class-free arm. The observed class effect on CLIP, supplied minus absent, was **+0.07947 [+0.05058, +0.10824]** at 6 dB and **+0.01098 [+0.00338, +0.01900]** at 8 dB. The intervals are pointwise 95% paired bootstrap estimates using ten images as the sampling units.

A separate exploratory check scores 120 outputs formed from the three later receptions in each class condition. It keeps the received ID when three generated candidates do not all agree. The previous two receptions informed that rule and are excluded from these estimates. All trials use the same ten images. The control assumes known classes at no airtime cost. Neither a held-out test nor training is included.

In `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage81_complete.py` to compare the raw-score summaries, the five disjoint blocks and the earlier 120 pairs. Run `python verify_stage81_followup.py --out rebuilt` to replay the later-trial vote check.

## Stage 81 · Cumulative class comparison, trials 0 and 1

[Supplementary image scores for unanimous replacement](reports/TokCom_stage81_unanimous.md) · In each class condition, replace a CRC-masked position only if all three candidate IDs agree. The 80 scored outputs use the same 40 stored receptions. This is an exploratory receiver rule chosen after inspecting token errors. It adds no new independent images or primary generation pairs. Run `python verify_stage81_unanimous.py --out .` in the experiment directory to rebuild the supplement from the public metrics.

[Chinese report](reports/TokCom_stage81_trials01.md) · [Paired figure](reports/TokCom_stage81_trials01.svg) · [120 matched rows](reports/TokCom_stage81_trials01_120_pairs.csv)

We added 60 class-free outputs for trial 0 and retained the 60 from trial 1 exactly once. This brings coverage to **120 of 300 pairs** on 40 saved receptions. Trials 2–4 remain. Each trial holds ten development images at both SNRs with three fixed generation seeds. For each output the paired control uses the same CRC mask and seed with the true class supplied. The reference seed reproduces all 10,240 historical token IDs in the class-free arm.

CLIP differences (class supplied minus absent) are **+0.07848 [+0.04183, +0.11446]** at 6 dB and **+0.00696 [-0.00024, +0.01412]** at 8 dB. Intervals are pointwise 95% paired bootstrap estimates over ten images, keeping trials, seeds and SNRs together. These are within-panel contrasts. Class transmission costs, independent test images and additional channel simulations are outside this comparison.

Run `python verify_stage81_prefix.py` in `experiment/tokencom_inspect/tokencom_reproduction` to recompute the estimates. CI also regenerates the report, figure and CSV from the public evidence and compares their bytes.

## Stage 81 · Matched three-seed class ablation, trial 1

[Sensitivity after excluding the shared reception](reports/TokCom_stage81_overlap.md) · The 80 other archived receptions still share the same ten development images. The historical seed gives a +0.01649 CLIP class effect at 8 dB on those four trials, compared with -0.00112 on trial 1. This is a post hoc check, not additional generation. Run `python verify_stage81_overlap.py` for the cross-check.

[Chinese report](reports/TokCom_stage81_trial1.md) · [Figure](reports/TokCom_stage81_trial1.svg)

60 fresh class-free MaskGIT outputs and 60 matched supplied-class controls. Ten images, two SNRs, three seeds and one stored reception per image and SNR. Each original seed reproduced the historical output and both dummy-label probes passed. This is the first balanced subset of the planned 300 class-free runs. It must not be counted twice.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_stage81_cmi.py --trial1`. The public replay recounts paired ID transitions and recomputes the image-level intervals without weights. The archive study below uses five receive trials with a single seed. Its first-seed records overlap this panel.

## Stage 81 · Class information and packet masks at six SNRs

[Chinese report](reports/TokCom_stage81_factorial.md) · [Figure](reports/TokCom_stage81_factorial.svg)

Archival analysis of the single stage62 seed. All 300 stored receptions from ten development images are paired across class present/absent and receiver CRC/reference packet masks. At 6 dB, supplying the class improved CLIP by 0.07212 under CRC. The same difference at 8 dB was 0.01296. The class contrast is different from the gain over direct decoding. No new inference is included in these estimates.

Run `python verify_stage81_factorial.py` in `experiment/tokencom_inspect/tokencom_reproduction` to replay 196 paired estimates from 1,500 stored method scores and position flags. `python report_stage81_factorial.py` rebuilds the figure and report.

A separate matched three-seed run is defined in `evidence/stage81_plan.json`. It uses a dummy label with w=0, a hook checking every transformer call and two alternate-label probes. The 300 planned coordinates are matched to stage80 at 6 and 8 dB. Progress must be read from the audited outputs, never inferred from the plan.

## Paired 6 and 8 dB seed experiment (stage 80)

[Chinese report](reports/TokCom_stage80_multiseed.md) · [Figure](reports/TokCom_stage80_multiseed.svg)

All 300 generation cells and 100 distinct saved receptions are complete on ten development images. Three fixed MaskGIT seeds per CRC mask with the supplied class. The original seed reproduced all 100 reference outputs at the ID level. No new channel simulation or tuning on the sealed holdout.

The complete five-trial panel includes the 60 stage79 results once and adds 240 fresh model calls. Do not add the two panel counts. The public replay checks equality of all 60 common rows.

At 6 and 8 dB, respectively, two different seeds changed an average of 129.11 and 39.85 of 256 IDs. The public replay uses MSB-first equality bitmaps and per-image scores, with 20,000 paired image bootstrap draws. Seeds and receive trials are repeated observations of the same images.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_multiseed.py 80` with NumPy. This verifies reported counts, paired differences and uncertainty against the published evidence. Running the model needs the matching local inputs, environment and original weights. The full paper dataset and feedback accounting remain unresolved.

## Paired 6 and 8 dB seed experiment (stage 79)

[Chinese report](reports/TokCom_stage79_multiseed.md) · [Figure](reports/TokCom_stage79_multiseed.svg)

All 60 generation cells and 20 distinct saved receptions are complete on ten development images. Three fixed MaskGIT seeds per CRC mask with the supplied class. The original seed reproduced all 20 reference outputs at the ID level. No new channel simulation or tuning on the sealed holdout.

At 6 and 8 dB, respectively, two different seeds changed an average of 125.27 and 37.80 of 256 IDs. The public replay uses MSB-first equality bitmaps and per-image scores, with 20,000 paired image bootstrap draws. Seeds and receive trials are repeated observations of the same images.

From `experiment/tokencom_inspect/tokencom_reproduction` run `python verify_multiseed.py 79` with NumPy. This verifies reported counts, paired differences and uncertainty against the published evidence. Running the model needs the matching local inputs, environment and original weights. The full paper dataset and feedback accounting remain unresolved.

This folder preserves the recurring reproduction work separately from the repository's earlier experiments. Stage numbering and results here belong to this folder's own sequence.

## Selective retransmission, coverage and image quality

[Coverage, cost and conditional quality](reports/TokCom_重传与图像质量_2026-12-14.md) · [SNR breakdown](reports/TokCom_stage77_transport.svg)

All 900 policy coordinates are accounted for. They contain 596 distinct received containers. On the same 300 channel records, header protection produced 81 finite images, header plus z produced 148, and the equal-packet front control produced 76. Respectively 11, 12 and 14 containers were byte-exact. All 169 distinct finite input and image pairs have PSNR, LPIPS and CLIP scores.

Adding z protection retained all 81 original successes and added 67. The cost increased by 79.65 forward QAM symbols per frame on average, without a feedback airtime model. On the 81 shared successes only seven input payloads changed. The paired PSNR delta was +0.1452 dB. Separate conditional means are affected by the different coverage. This is a Cheng development diagnostic, not a paper curve.

Run `python verify_stage77_transport.py` inside the snapshot experiment directory to reconstruct per-SNR counts, costs and paired quality from the public coordinates and scores. Use `python plot_stage77_transport.py --input ../../../evidence/stage72_policy_audit.json --output transport.svg` to rebuild the figure.

A fresh three-process replay compared each of the 596 payloads against the first run. Identical finite pixels on 169 inputs, matching erasure status and error on 427, and 0 differences. This is repeatability for the frozen payloads. It does not establish correctness of corrupted images. See `evidence/stage78_replay_audit.json`.

## Paired replays and reference intervention (stage 76)

[Controlled TokCom and Cheng results](reports/TokCom_解码重放与参考答案对照_2026-12-14.md) · [256-position map](reports/TokCom_stage76_positions.svg)

The recovered VQGAN exactly reproduced 2,560 IDs on ten development images. At the first 6 dB receiver-CRC coordinate, MaskGIT matched all historical IDs. Changing only the scoring reference left generated IDs and pixels unchanged while the returned statistic moved from 13/256 to zero. Changing only the seed changed 122 IDs. An independent VQ decoder reproduced all three pixel digests. This is one controlled example with supplied class information.

Clean compatibility passed on 110/110 images. Two separate bounded processes replayed 50 corrupted inputs and two clean controls each. There were 0 corrupted status or pixel disagreements compared with the original decoder's 26. The bounded variant returned finite pixels on 18 corrupted frames plus 8 byte-exact frames in the 300-frame single-transmission cohort. Preserve erasures in the denominator. This diagnostic does not validate the original decoder, establish valid reconstruction of corrupted streams or reproduce the paper's baseline.

Run `python verify_stage76_public.py` from the snapshot experiment directory for an asset-free recount. For local inference the original assets are required. Re-encode with `cache_stage26_official_tokens.py` to `runs/stage76_restored_vq_tokens.npz`, prepare and execute `stage76_tokcom_replay.py`, then run `audit_stage76_tokcom.py` and `verify_stage76_pixels.py`. Only equality indicators, aggregate results and hashes are published.

## Checkpoint reconstruction, receiver diagnostics and paired uncertainty (stages 69–75)

[Progress report in Chinese](reports/TokCom_复现实验进展_2026-12-14.md) · [Token definitions and SNR curves](reports/TokCom_stage69_token_metrics.md) · [Paired 8 dB intervals](reports/TokCom_stage75_holdout_intervals.md) · [Paper and author clarification](reports/TokCom_阶段69论文对齐核查_2026-12-14.md)

All three local Cheng rate-grid checkpoints were regenerated from the pinned stock model in a separate directory. All 300 optimization records, 30 calibration containers, 30 reference pixel hashes and three checkpoint hashes match the archived grid. There was no reselection. The old stage68 startup failure and the original stage67 decoder instability are retained. Bounded decoding must pass the 110-image pixel-identity gate before either corrupt phase. The stage72 policy plan covers 900 coordinates and 596 distinct payloads. A plan alone provides no image-quality result.

The [author clarification](https://github.com/liqiao19/TokenCom_Code/issues/1#issuecomment-7255616211) distinguishes masked correct positions divided by all positions from residual token error. Stage69 recounts 614,400 positions from 900 development receptions. Stage75 revisits all 500 stored holdout receptions, clustering trials within image and bootstrapping within each class. All three exploratory soft gates improve the three quality endpoints and reduce token identity on this sample. No gate was selected on the holdout. Run `python verify_stage75_published.py` inside `experiment/tokencom_inspect/tokencom_reproduction` with NumPy for an asset-free replay of all 20 intervals.

Stage70 reconstructs 900 containers and independently checks 4,500 CRC decisions. Stage71 explains why equal success totals concealed 26 discordant corrupted inputs. Stage73 tests a post hoc frame-check extension, with 15,000 independently checked settings. The equal-budget analysis charges for control metadata but assumes its reliable delivery. The actual control link and feedback airtime remain unmeasured. These experiments do not establish the original paper's ImageNet100 data, complete resource protocol or published curves.

Local execution requires the matching original research assets, raw channel records and native build. To reconstruct missing Cheng weights in an unstarted replica, use `rebuild_stage69_grid.py` then `verify_stage69_recovery.py`. The gated worker chain is `resume_stage69.py`, followed by `verify_stage71_progress.py --require-complete`. On the recorded stage70 inputs, run `run_stage72_policies.py --prepare` once, then `run_stage72_policies.py --run`, `audit_stage72_policies.py`, and `evaluate_stage74_perceptual.py` using the appropriate frozen environments. Existing runs must be preserved. Raw images, local paths, model weights and binary outputs stay outside this snapshot.

## Earlier evaluation

Author VQGAN/MaskGIT weights and demo PHY have been exercised on ten development images across five receptions. Exact token counts, original-image PSNR, LPIPS and CLIP are recorded with explicit input conventions. CRC recovery can reduce exact token accuracy; soft-channel selection gives small development-image quality changes that require new-data validation.

A project-disjoint 100-image holdout and its protocol were frozen before selection/inference. Stage 45 caches author token IDs and five PHY receptions per image, with per-file identity locks and resumable atomic writes. See evidence/stage45_cache_audit.json and the separate recovery/metric coverage below. The frozen 8 dB holdout evaluation is complete and must not be used for further strategy tuning.

## Frozen evaluation coverage

- Recovery: 500/500 receptions; 100/100 images have five complete trials.
- Image metrics: 500/500 receptions, six paths per reception; 100/100 images have five metric trials.
- See `evidence/stage46_output_audit.json` and `evidence/stage47_metric_file_audit.json` for actual audited coverage. Recovery completion alone does not establish metric completion or paper-wide performance. The complete summary entry point requires every image and trial.

## Files and execution layout

- `reports/` contains Chinese progress reports; `evidence/` contains machine-readable summaries and frozen identities.
- `experiment/tokencom_inspect/tokencom_reproduction/` contains experiment scripts and local dependencies.
- Obtain author code at commit `0422ed32dcde3347e0bb6697f343f7a9ff7b3214` from https://github.com/liqiao19/TokenCom_Code and place it in `experiment/tokencom_official_reference/`.
- Restore the frozen image list and local image files under the code directory's `data/imagenette_stage44_holdout/`. Restore protocol/lock JSON files into its `runs/` directory. Raw images, large weights and generated caches are excluded from Git.
- Author weight identities and settings are in `evidence/stage44_frozen_protocol.json`. Obtain the weights from the author's referenced public source; do not substitute community token caches.
- Token encoding uses the main PyTorch environment. PHY caching uses TensorFlow 2.15.1 / Sionna 0.19.2 in a separate environment. Run `cache_stage45_holdout_tokens.py`, then `cache_stage45_holdout_phy.py`, then `audit_stage45_caches.py` from the code directory. Locks reject changed scripts on resume.

## Continuing the frozen evaluation

Restore `evidence/stage44_holdout/{manifest.json,test.jsonl}` and the protocol into the local paths above. `restore_stage44_images.py --parquet PATH` reconstructs exactly the selected images from the source parquet pinned by SHA-256; it does not resample images.

After the stage45 cache audit is complete, run `run_stage46_frozen_recovery.py`. Its fixed computation window saves complete receptions and resumes missing cases under the same script lock. `audit_stage46_outputs.py` validates saved input identity, preservation of unmasked positions and exact gate definitions without performance aggregation.

`evaluate_stage47_frozen_metrics.py` writes per-reception metrics under a separate execution lock; outcomes are not used to select settings. `summarize_stage47_complete_holdout.py` refuses an incomplete evaluation: it requires all 100 images and five receptions for all six paths. Preserve source and execution locks between sessions.

## Complete frozen summary

All 100 images and five receptions are represented in `evidence/stage47_complete_holdout_summary.json`. It contains six-path means, paired per-image differences and all per-image values. Trial means are computed within image before averaging images. No exploratory gate fraction is selected. This completes the frozen 8 dB evaluation. Stage 53 adds an analytic payload TCE reference, an exploratory development CMI comparison and ideal correct-token VQGAN references. Resource-equivalent baseline experiments, broader CMI validation and paper-wide multi-SNR reproduction remain open. Engineering feedback protocols are evaluated separately.

## Interpretation

The holdout is disjoint from prior project image files and decoded pixels, not proven disjoint from public ImageNet pretraining. Author oracle masks require sender truth; CRC masks use receiver checks. Paper TCE/retransmission baselines, CMI ablation, resource-equivalent comparisons and multi-SNR reproduction remain incomplete. Engineering feedback/control protocols are separate extensions. Development results are not paper-wide performance claims. Three exploratory gate fractions are all reported; none is selected from holdout outcomes.

## Separate multi-SNR development pilot (stage 54)

The completed primary 100-image holdout stays frozen. A separate preplanned pilot uses the old ten development images at 6, 6.5, 7, 7.5, 8 and 9 dB, five receptions each (300 total). Current audited coverage: PHY 300/300; four-path paired generation/metrics 300/300. Complete PHY SNR groups: 6/6. Modes w=0 and w=1 use the same sender-truth oracle mask and fixed generation seed. The paths are direct decode, without CMI, with CMI, and ideal correct-token decode.

Only complete 50-reception SNR groups receive outcome summaries. Current complete groups: 6/6. Incomplete groups report coverage only. This author-demo fixed interleaver and ten-image pilot do not establish paper-wide multi-SNR reproduction. Ideal correct-token decode does not simulate physical retransmissions.

Resume `cache_stage54_development_phy.py` in the separate Sionna environment, audit with `audit_stage54_development_phy.py`, then run `run_stage54_development_multisnr.py` and `audit_stage54_development_recovery.py` in the PyTorch environment. Preserve plan and execution identities; restore local inputs named by the plan. `sync_github_worktree_from_api.py` verifies a published unsigned commit and full Git tree when native fetch is unavailable.

## Convention alignment audit (stage 55)

`evidence/stage55_input_convention_audit.json` verifies four pinned author files against remote Git blob identities. The published training code maps input x to 2*x-1 before VQ encoding, while the demo notebook directly encodes ToTensor output. The demo LPIPS call also differs from the explicit normalization convention in this frozen evaluation. This is a source-path discrepancy, not proof of checkpoint training provenance or a causal explanation for quality.

`evidence/stage55_range_diagnostic_plan.json` preregisters a separate four-condition noiseless development diagnostic. Stage 55 saves this plan without executing it. No primary or active multi-SNR settings change. Complete PHY statistics and CRC/payload masking exposure are separately recorded in `evidence/stage55_complete_phy_mask_exposure.json`; they do not measure generation damage.

## Executed convention diagnostic (stage 56)

The preregistered four-condition noiseless VQGAN diagnostic now has 10/10 audited development images. Complete results report all input/output mappings without choosing a winner. See `evidence/stage56_range_audit.json`. Token-ID differences between encodings are not channel TER. These results do not change the primary holdout or active multi-SNR settings.

The separate fixed-50%-mask token-prior diagnostic covers 10/10 audited images. It compares both tokenizations with and without class conditioning using saved logits. Cross entropy is recomputed over the author's full 1025-class output; top-1 accuracy is measured only at 128 masked positions per image. This is not iterative generation or channel recovery. See `evidence/stage56_prior_probe_audit.json`.

## Separate matched end-to-end conventions (stage 57)

The preregistered old-development comparison now has 50/50 demo-pipeline cases and 50/50 training-code-convention cases, representing 50/50 complete image/trial pairs. Four paths are recorded per case. 12 demo cases are reused only after exact identity checks; 88 cases are computed by this study. Both PHY streams have 50 audited receptions; 50 new simulations and 50 inherited demo PHY references are distinguished.

The two conventions are x -> raw decode y, and 2*x-1 -> (y+1)/2 for every metric path. Same images, 8 dB, noise seeds, code/modulation, class modes and generation parameters are retained. Each stream uses its own true-error oracle mask; both class modes share that mask within the stream. No cross-pipeline quality means are released until all 50 pairs and all four paths are complete. See `evidence/stage57_comparison_audit.json`; this independent namespace does not alter the frozen primary or the original six-SNR grid.

Resume `run_stage57_convention_comparison.py`, audit with `audit_stage57_convention_comparison.py`, then render a session with `report_convention_comparison.py --session runs/SESSION.json`. The frozen reuse-source manifest prevents later original-grid progress from changing this study's initial identities.

## Resumed six-SNR model study (stage 59)

The matched convention study is complete at 100 pipeline receptions and 50 pairs; its frozen audit and all 100 case files remain unchanged. Stage 59 resumes the original independently locked six-SNR model study from 72/300. Current model coverage: 300/300; new model cases this window: 228. PHY remains 300/300, with 0 new physical simulations this window. No matched-convention case is transferred into the original grid. Incomplete SNR groups receive coverage only, without quality means.

Publication follows draft PR #2 on `reproduction/automation-30-stage58`. Use `sync_github_worktree_from_api.py --branch BRANCH --commit SHA --expected-parent PARENT --receipt runs/RECEIPT.json` for exact tree/commit synchronization on the selected existing branch. The explicit branch is checked before staging or ref mutation; isolated Git contract checks cover rejection and idempotence.

## Independent randomized packet assignment (stage 60)

The prior fixed-grid study stays complete at 300/300, the primary holdout at 500/500 and the convention study at 100/100. A separately preregistered study now has randomized PHY 300/300 and four-path models 217/300. The 4 diagnostic transmissions are separate from formal receptions. The fixed complete baseline audit was pinned before first new inference.

Each image has a fixed PCG64 permutation shared across five trials and six SNRs. Packet errors are defined in transmitted packet coordinates; received IDs and both masks are inverse-permuted before model processing. All other model/channel/metric identities are retained. Completed SNR groups alone receive paired quality means; current complete paired groups: 0/6. This is an old-Imagenette sensitivity study, not paper-wide ImageNet100 replication.

Resume `run_stage60_randomized_recovery.py`, then `audit_stage60_randomized_recovery.py` and `audit_stage60_paired_packetization.py`. Render `report_randomized_session.py --session runs/SESSION.json`. Keep the execution spec, permutation helper, scripts and locks unchanged. The pure permutation/mask checks, actual auditor fixtures and paired-aggregation gates have separate bounded receipts. Noisy high-SNR and exact noiseless diagnostic checks are labeled separately.

## Completed pairing and actual packet ARQ (stage 61)

The randomized four-path model study is complete at 300/300, including 83 new cases this round and all six complete fixed/random pairs. All four paths and per-image differences are retained without choosing a winning permutation.

The separate padded-packet experiment completes 300/300 frames and 900 VQGAN endpoint metric rows across single pass, receiver CRC ARQ and sender-oracle ARQ. Attempts are simulated with independent packet/attempt noise, capped at 32, with wrong CRC acceptances and censoring retained. Each first pass is 1664 QAM symbols (40 payload + 11 CRC bits, half-rate convolution, 2 padding bits per packet). Forward data only: feedback/header/CMI airtime is not modeled. The earlier 1632-symbol MaskGIT results are not a matching-framing baseline.

Metric accounting records 298 actual decoder forwards and 612 rows using exact same-image clean-ID references. No MaskGIT inference is claimed for ARQ endpoints. Two noiseless packet diagnostics and 14 pure accounting/metric checks are separate from 300 formal frames. The initial Mapper shape preflight correction and its replaced lock are preserved.

Next: `stage61_matched_padded_recovery_plan.json` and 300 audited canonical first-pass inputs prepare an independent six-path neural comparison under the same 1664-symbol framing. Implement and lock its runner/auditor before new inference. This round performs zero Transformer recovery cases in that new study. Keep all prior frozen studies unchanged; ImageNet100, Cheng and complete resource-equivalent paper replication remain open.

## Matched padded neural recovery (stage 62)

Implemented the separately locked six-path runner and auditor. Audited coverage: 82/300 receptions, six paths each. Uses the 300 existing 1664-symbol first-pass inputs, separate oracle/CRC masks, and frozen model/metric conventions. No new PHY and no copying old unpadded generated endpoints. Incomplete SNR groups receive coverage only. Resume `run_stage62_matched_recovery.py`, then `audit_stage62_matched_recovery.py` and `report_stage62_matched.py`. The six pure mask/metric validation checks are independent of real model evaluations.

## Matched padded continuation (stage 63)

Continued from 82 cases with the identical runner, inputs and execution lock. Current independently audited coverage: 194/300 receptions; new this round: 112. The first 82 case hashes remain unchanged. Stage62 session receipts are frozen separately. Resume the same locked runner for missing cases. Quality means require 50 receptions per SNR; no incomplete-SNR means are published.

## Matched padded completion check (stage 64)

Continued from 194 unchanged cases with the identical execution lock. Audited coverage is 300/300 with 6 complete SNR groups. Each complete group compares all six neural paths with all three same-framing ARQ endpoint policies, including per-image paired differences. Direct decoder endpoints are checked against the identical first-pass ARQ endpoints before comparison. Feedback/header/CMI airtime is excluded; ideal correct tokens remain a quality reference, not a realizable retransmission policy. Full paper replication remains incomplete. See the stage64 report and comparison audit.

## Cheng byte-stream preparation (stage 65)

Audited 20/20 clean stock-codec cases across anchor/attention quality 1 and the same ten old development images, with two fresh-process decoding checks. Actual entropy bpp and custom 34-byte CH65 header costs are distinct from likelihood estimates. Stock rates are about 3.2 times the paper's stated ~0.04 bpp target; these are not paper-rate-matched baselines. Native upstream rANS/CDF extensions were built in a separate Windows environment from hash-pinned source/toolchain archives. No native binaries, checkpoints, image arrays or compressed image streams are exported in this Git snapshot.

A separately planned one-update training smoke and fixed 100-update balanced proxy pilot exercise optimization and checkpoint/RNG state. They use existing training images with frozen evaluation identities excluded, and do not establish paper checkpoint/data provenance. See the pilot audit for actual update/calibration coverage. `verify_imagenet100_manifest.py` checks a supplied 100-class manifest and file hashes; structural validity is explicitly separate from author provenance. Full paper reproduction remains incomplete.

## Fixed-budget Cheng calibration and frozen endpoint (stage 66)

All three independent 100-update Anchor arms complete on the same disjoint training images/order/seed. The preregistered rate-only selector chooses `lambda_00015` from all ten development images; all 30 fresh-decoder pixel hashes agree. It is frozen before the independent existing ten-class 100-image clean holdout. Held-out actual entropy rate is 0.042954 bpp, container rate 0.047104, PSNR 23.673 dB, LPIPS 0.452458, CLIP 0.643420. Five preregistered independent held-out decodes reproduce pixels exactly. No held-out training/reselection occurs.

Actual custom-container first-pass cost is 2017.34 QAM symbols versus the earlier 1664-symbol TokCom framing reference, so this is not complete resource matching. A separate physical variable-packet byte study covers 300/300 frames with CRC, single-pass and oracle stopping traces; 6/6 SNR groups are complete. Engineering CRC endpoint quality is complete for all 300 frames: 299 exact-byte clean references and one actually decoded corrupt frame (PSNR 8.612 dB). All outcomes are retained. Corrupt single-pass endpoint quality remains incomplete, with no failure imputation. This is not a complete noisy Cheng paper benchmark.

The arXiv v4/v5 case-study source is identical; v5 adds a code URL in the abstract and build metadata. Focused TER/config facts also match the original journal text cache, without re-verifying the journal PDF. Exact paper ImageNet100 identities, Cheng recipe/checkpoint and complete feedback/control/CMI airtime remain open. 17 new pure checks bring the CI protocol total to 60. See stage66 session and source receipts. Full paper reproduction is incomplete.

## Single-pass receiver outcomes and reproducibility gate (stage 67)

All 300 frozen single-pass receptions are classified under a preregistered erasure policy. First-run observations: 49 finite-image endpoints and 251 erasures, retaining all 50 frames per SNR. Decoded-subset quality is explicitly conditional; no whole-group mean is provided when any image is missing. There is no training, checkpoint/holdout selection or new PHY simulation.

All 52 native inputs (50 corrupt eligible streams and two clean positive controls) are replayed in an independently initialized process. Outcome changes: 8; changed finite-pixel hashes: 18. Clean controls reproduce exact pixels. Corrupted-stream reproducibility gate passed: False. Protocol/CI success must not be read as acceptance of unstable model outputs. First-run conditional means are observations, not stable paper baseline curves. Setup timeouts are retained separately from decoder erasures; runtime overlays preserve the science plan and unchanged checkpoint tensors.

A separate 12-case perfect-metadata diagnostic replaces only the header, leaves received entropy bytes untouched, and records its unaccounted metadata assumption. A new header-only CRC-ARQ policy is independently replayed on all 300 saved PHY traces with explicit forward-symbol and logical-feedback accounting, but no image-quality claim. Exact paper data identities, author recipe and complete resource protocol remain open. Eleven new pure policy checks bring CI protocol checks to 71. See stage67 source/audit/report receipts. Full paper reproduction remains incomplete.

## Historical status at stage 68, before checkpoint reconstruction

A separately named native diagnostic backend passes 8 local native checks and a 1000-case complete entropy compatibility corpus with 2000 truncated-input rejections. The incomplete first tiny-sequence corpus and both startup failures remain documented. Model compatibility is NOT established: the exact stage66 checkpoint is missing. Zero of 110 planned clean-image checks have completed; damaged-input replay is gated on all clean checks passing. The stage67 scientific reproducibility gate remains failed. No training, PHY simulation or holdout selection was performed. See stage68 session status and report. Full paper reproduction remains incomplete.
