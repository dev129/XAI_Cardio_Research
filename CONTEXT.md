# CONTEXT — PhysioDKS-IncepSE project handoff

> New Claude session: read this file first. It summarizes a long earlier session.
> The user (M.Tech student) prefers Hinglish, concise, structured answers, and
> **writes the paper text themselves** — help with structure, checks, figures, tables.

## 1. Project in one line
12-lead ECG multi-label **rhythm** classification (9 classes). Train on **PTB-XL**,
test zero-shot on **Chapman-Shaoxing + Ningbo (45,152 ECGs)**, compare 4 models,
explain with lead-resolved Grad-CAM + built-in gates.

- Notebook: `coding/PhysioDKS_IncepSE_CrossDataset_XAI.ipynb` (committed, clean).
- The user ran it on real data; the executed copy (with outputs) lives only on their side.
- Branches: `claude/loving-clarke-05lrxt` = main work (notebook). `experiment/new-idea` = this branch, for new experiments.

## 2. Pipeline (locked)
- **Labels:** PTB-XL SCP → SNOMED mapping, `rhythm9` label set: NSR, AFIB, AFL, PAC, PVC, STach, SBrady, RBBB, LBBB.
- **Split:** PTB-XL folds 1–8 train, fold 9 val (thresholds + checkpoint), fold 10 test. Chapman = external, never trained on.
- **Preprocessing:**
  - resample to 100 Hz
  - Butterworth 0.5–40 Hz, zero-phase (`sosfiltfilt`)
  - per-lead z-score
  - 10 s × 12 leads
- **Models:** ResNet1D, InceptionTime, IncepSE, **PhysioDKS-IncepSE** (proposed).
- **PhysioDKS front-end:**
  1. depthwise per-lead convs, k = 5/11/21, Gaussian-derivative init
  2. **DKS gate** (log-RMS energy → LayerNorm → softmax over branches)
  3. InstanceNorm
  4. **Lead-SE** (descriptor taken before IN, gate applied after IN)
  5. IncepSE backbone with mean+std squeeze
- **Training:**
  - BCE loss
  - AdamW, OneCycleLR
  - AMP, grad-clip 1.0
  - seed 42 (single seed)
- **Stats:** paired bootstrap (AUC), Wilcoxon (saliency).

## 3. Key results (seed 42)

| Model | PTB-XL AUC | Chapman AUC |
|---|---|---|
| ResNet1D | 0.961 | 0.880 |
| InceptionTime | 0.946 | 0.908 |
| IncepSE | 0.968 | 0.929 |
| **PhysioDKS-IncepSE** | **0.974** | **0.929** |

- PhysioDKS vs IncepSE: **not significant** (p = 0.24 PTB-XL, 0.91 Chapman). Parameter difference ≈ 22k.
- Chapman macro-F1, PhysioDKS:
  - **0.500** with fold-9 thresholds (deployable)
  - **0.669** with oracle thresholds (tuned on Chapman, analysis only)
  - → bottleneck = **threshold transfer / label shift**, not ranking.
- **Label shift:** AFL ≈0.3% in PTB-XL vs ≈20% in Chapman; SBrady ≈3% vs ≈35%.
- **QRS enrichment** = (CAM share inside R±60 ms) / (time share of those windows):
  - PVC: 1.06 (ResNet1D) → 1.33 (PhysioDKS)
  - AFIB: 0.89 (< 1, attention between beats, as expected)
- **Lead importance** matches textbook leads (RBBB→V1, LBBB→I/V6).
  - Values recovered from the heatmap: `handoff/lead_values_recovered.json` (±0.005).

## 4. Agreed framing for the paper
Not "most accurate model". Claims:
1. Same accuracy as IncepSE, with **built-in interpretability** (DKS spectra + Lead-SE gates).
2. Under hospital shift the bottleneck is **threshold calibration / label shift**.
3. XAI agrees with clinical knowledge.

**Limitations:**
- single seed
- no P-wave delineation: wave masks are fixed windows around R (QRS R±60 ms; PQRST −250…+450 ms)
- no few-shot adaptation

**Future work:**
- few-shot threshold recalibration on Chapman
- PTB-XL+ fiducials to validate the wave masks
- multi-seed runs
- optionally, grounded LLM (Gemma) explanations

## 5. Paper status
- The IEEE draft (`Amit_IEEE.tex`, uploaded as a zip, not in this repo) is still the **old MIT-BIH paper** (ECGNet-AELU, LIME/SHAP, TFLite).
- The user rewrites it section by section.
- **Agreed figure/table map:**
  - Fig. 1: label shift (`fig02_label_prevalence_shift`)
  - Fig. 4: workflow (`handoff/figures/workflow_diagram.png`)
  - Fig. 5: architecture (`handoff/figures/physiodks_architecture.png`)
  - Fig. 7: dumbbell (`fig06a`)
  - Fig. 9: threshold transfer (`fig06d`)
  - Fig. 10: Grad-CAM AFIB/RBBB (`fig07a_*`)
  - Fig. 11: lead importance (`fig07b` or `handoff/figures/lead_importance_by_class.png`)
  - Fig. 12: DKS spectra (`fig07c`)
  - Optional figures: `fig03b`, `fig03c`, `fig05`, `fig06b`
  - Tables:
    - I: literature summary
    - II: datasets (`label_counts.csv`)
    - III: complexity (`training_summary.csv`)
    - IV: benchmark (`benchmark_summary.csv`)
    - V: significance (`significance_paired_bootstrap.csv`)
    - VI: saliency (`xai_saliency_metrics.csv`)
- **Next step agreed:** the user finishes cleanup + title/abstract, then sends the CSVs. Claude fills the tables from the CSVs, so no number is invented.

## 6. References
- `handoff/latex/mybibfile.bib`: 50 entries; DOIs/URLs checked.
- Core ~25 keys to actually cite:
  - wagner2020ptbxl, zheng2022chapmanningbo, zheng2020chapman, goldberger2000physionet
  - reyna2022issues, xiao2023review, strodthoff2021benchmark, hannun2019cardiologist, ribeiro2020automatic
  - he2016resnet, ismailfawaz2020inceptiontime, hu2020senet, cao2023incepse (verify author list), li2019sknet, lee2019srm, ulyanov2016instancenorm, pan2018ibnnet, martinez2004wavelet
  - loshchilov2019adamw, paszke2019pytorch, efron1994bootstrap, wilcoxon1945
  - selvaraju2017gradcam, maurer2026xgnn4mi, pan1985qrs
- Avoid or demote:
  - garg2024ecglens (student report)
  - abubakar2025ecgnet, mohammed2026hybrid (intra-patient, inflated)
  - preprints (mert, bhatt, mehdi, zhou, silva): label them as preprints
- Never compare our AUC directly with Strodthoff/Mert: their label space is different.

## 7. Other files in `handoff/`
- `latex/slides_fixed_main.tex`: the user's Beamer deck (39 slides) with dimension fixes. Needs the user's `HKUSTstyle.sty` to compile.
- `figures/lead_importance_body.png`: lead placement + Lead-SE on a body.
- `figures/lead_importance_by_class.png`: Grad-CAM lead share per class.

## 8. Working rules
- Don't create PRs unless asked.
- Keep the user's personal details out of external requests.
- Don't write the paper prose for the user: give structure, checks and LaTeX skeletons; numbers only from their CSVs.
- Be token-efficient: the user dislikes unnecessary heavy work.

## 9. New experiment (experiment/new-idea): `coding/ptbxl_s4d_labelshift.py`
- Single script, same locked protocol + same cache files as the notebook.
- Models: IncepSE (reference) | S4D (bidirectional diagonal SSM) | PhysioDKS-S4D (DKS front-end + S4D).
- Label-free label-shift adaptation on Chapman: vector-scaling calibration (fold 9) -> EM target-prior
  estimation (Saerens 2002) -> plug-in expected-F1 thresholds. Compared with the source-threshold (0.500)
  and oracle (0.669) regimes. Tables: benchmark, threshold_regimes, prior_estimation, significance.
- Not yet run on real data (no torch/data in the cloud container); numpy simulation of the EM part checked.
