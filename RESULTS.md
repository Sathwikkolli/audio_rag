# Results and findings log

A running lab notebook: every experiment, run and notable observation, **newest first**.
Each entry records what was run, the raw numbers, what they mean, and what changes next.
Failures and bugs are logged too. They are part of the result.

Polished write-ups live in each experiment's README; this file is the full record.

---

## 2026-12-06 · Chunking benchmark, step 0: preprocessing (first run)

**What we ran:** `python experiments/chunking/preprocess.py` on all 21 papers, default `settings.py`.
It turns each PDF into labelled blocks (paragraph / table / caption), each with its section and page,
after removing running headers/footers, figure-internal text (axis labels) and the reference list.

**What we saw:** 2,292 blocks. Word counts per paper (`raw` = what the old `loader.py` sees):

| paper | raw | kept | kept% | sections | tables | captions | hdr/ftr dropped | fig text dropped | refs dropped |
|---|---|---|---|---|---|---|---|---|---|
| adaptive_framewise_wm | 9948 | 8202 | 82% | 18 | 9 | 5 | 180 | 11 | 1935 |
| antispoofing_survey | 25729 | 16632 | 65% | 10 | 8 | 2 | 0 | 43 | 9659 |
| audio_wm_algorithm_mdpi | 10318 | 8136 | 79% | 19 | 4 | 13 | 160 | 151 | 1843 |
| audioseal | 12007 | 5866 | 49% | 19 | 4 | 11 | 145 | 328 | 5398 |
| aura | 3652 | 2798 | 77% | 8 | 1 | 3 | 114 | 102 | 580 |
| aware | 5158 | 3972 | 77% | 12 | 3 | 4 | 99 | 208 | 838 |
| deepfake_feature_fusion | 4584 | 3832 | 84% | 13 | 4 | 3 | 0 | 0 | 723 |
| hubert_ecapa_deepfake | 4076 | 2796 | 69% | 14 | 2 | 4 | 126 | 0 | 1028 |
| invisible_wm_diffusion | 7578 | 6550 | 86% | 12 | 3 | 7 | 10 | 0 | 987 |
| melshield | 7394 | 6975 | 94% | 16 | 3 | 8 | 0 | 0 | 612 |
| perceptual_masking_wm_1998 | 7489 | 6622 | 88% | 22 | 1 | 13 | 198 | 0 | 550 |
| qamo | 3161 | 2313 | 73% | 13 | 2 | 6 | 0 | 141 | 629 |
| rnpm | 7992 | 5764 | 72% | 18 | 0 | 11 | 389 | 0 | 1660 |
| sok_audio_wm_robustness | 14591 | 11902 | 82% | 27 | 5 | 7 | 0 | 805 | 2115 |
| spread_spectrum_wm | 3471 | 2937 | 85% | 1 | 0 | 3 | 88 | 278 | 0 |
| superb_deepfake_benchmark | 3678 | 2755 | 75% | 12 | 3 | 1 | 0 | 0 | 1021 |
| telephony_source_tracing | 6430 | 4968 | 77% | 16 | 5 | 1 | 6 | 0 | 1279 |
| videoseal | 16945 | 16314 | 96% | 32 | 8 | 14 | 30 | 508 | 1970 |
| voicemark | 3853 | 2842 | 74% | 18 | 3 | 5 | 0 | 99 | 749 |
| wavmark | 8443 | 6664 | 79% | 27 | 7 | 8 | 15 | 380 | 1457 |
| xattnmark | 19216 | 7159 | 37% | 16 | 4 | 6 | 225 | 894 | 11367 |

Totals: 185,713 raw words → 135,999 kept, so **27% dropped**. That means the old page-dump loader indexes a large share
of non-content: reference lists, running headers, axis labels. The "refs" column is by far the biggest (46,400 words),
but it overstates real references because it includes the lost appendices (see below).

**What it means:**
- For most papers (65-96% kept) the structure comes out well: sections, tables with their captions, ordered columns.
- **Bug: appendices are dropped** in `xattnmark` and `audioseal` (both stop at page 9-10). Their appendix headings are
  written "A. ..." without the word "Appendix", so the reference cut never switches back on. Real content is lost.
- **Bug: `spread_spectrum_wm`** (older layout) gets one section and no reference cut: none of its headings match the rules.
- A few false headings from bold fragments (e.g. "A V", "1 K" in `xattnmark`); `rnpm` shows 0 tables
  (tables drawn without vertical lines are probably missed).
- Cost: ~9 min wall / ~54 CPU-min, mostly PyMuPDF table and drawing detection. Full runs belong in a SLURM CPU job.

**Next:** keep the current version for now (owner's call) and move on to gold labels. Fix the appendix and heading bugs
if any gold-label evidence sentence falls in the lost text.

---

## Figure retrieval: CLIP vs SigLIP vs vision-LLM descriptions (in progress)

Status: 103 figures extracted; 56/103 described by the vision LLM (Groq free tier: ~86 figures/day).
The GPU run happens once all 103 are described. Results go here.
