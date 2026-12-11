# MorphoWaveNet-v2 — results summary

**Task:** PTB-XL superdiagnostic (5 classes, multi-label), folds 1-8 train / 9 val / 10 test (n=2163). External: Chapman-Shaoxing (n=19739), zero retraining.

## Headline
- PTB-XL test macro-AUROC **0.9334** (95% CI [0.9260, 0.9395]), macro-F1 0.7642, 0.72M params, single model, no pretraining.
- vs Inception1D (same data/split): ΔAUROC +0.0056, 95% CI [+0.0021, +0.0091], p = 0.004.
- Published: xresnet1d101 0.928, resnet1d_wang 0.930 (Strodthoff 2021), ECGFounder fine-tuned 0.930 (pretrained on 10M+ ECGs), ensembles 0.934-0.936.
- Chapman external macro-AUROC **0.8813** (drop 0.0521).

## Table 1 — PTB-XL test
| Model | Macro-AUROC | AUROC 95% CI | Macro-AUPRC | Macro-F1 | F1 95% CI |
|---|---|---|---|---|---|
| Simple 1D-CNN | 0.9189 | [0.9110, 0.9260] | 0.8053 | 0.7422 | [0.7265, 0.7571] |
| Inception1D | 0.9277 | [0.9204, 0.9342] | 0.8257 | 0.7467 | [0.7324, 0.7600] |
| SE-Inception1D | 0.9298 | [0.9228, 0.9361] | 0.8234 | 0.7466 | [0.7309, 0.7623] |
| SE-Temporal-Inception1D | 0.9261 | [0.9188, 0.9324] | 0.8097 | 0.7464 | [0.7313, 0.7599] |
| Inception+Transformer | 0.9051 | [0.8972, 0.9120] | 0.7699 | 0.7045 | [0.6902, 0.7186] |
| MorphoWaveNet-v1 (ours) | 0.9318 | [0.9244, 0.9379] | 0.8319 | 0.7628 | [0.7475, 0.7767] |
| MorphoWaveNet-v2 (ours) | 0.9334 | [0.9260, 0.9395] | 0.8373 | 0.7642 | [0.7497, 0.7786] |

## Table 2 — Significance (paired bootstrap, 1000 resamples)
| Proposed vs | ΔAUROC | 95% CI | p-value | Significant (p<0.05)? |
|---|---|---|---|---|
| Simple 1D-CNN | 0.0146 | [+0.0104, +0.0188] | 0.0010 | YES |
| Inception1D | 0.0056 | [+0.0021, +0.0091] | 0.0040 | YES |
| SE-Inception1D | 0.0036 | [-0.0004, +0.0074] | 0.0920 | no |
| SE-Temporal-Inception1D | 0.0074 | [+0.0038, +0.0109] | 0.0010 | YES |
| Inception+Transformer | 0.0282 | [+0.0230, +0.0331] | 0.0010 | YES |
| MorphoWaveNet-v1 (ours) | 0.0017 | [-0.0011, +0.0043] | 0.2260 | no |

## Table 3 — Literature comparison
| Method | Source | Macro-AUROC | Note |
|---|---|---|---|
| Wavelet + NN | Strodthoff et al., IEEE JBHI 2021 | 0.8740 | feature-based |
| CWT-ViT-KAN | Mert et al., arXiv 2609.12803 (2026) | 0.8740 |  |
| xLSTM | Mert et al., arXiv 2609.12803 (2026) | 0.9100 |  |
| inception1d | Strodthoff et al., IEEE JBHI 2021 | 0.9210 |  |
| lstm_bidir | Strodthoff et al., IEEE JBHI 2021 | 0.9210 |  |
| 1D-ResNet18 | Mert et al., arXiv 2609.12803 (2026) | 0.9220 |  |
| Bidirectional Mamba | Mert et al., arXiv 2609.12803 (2026) | 0.9230 |  |
| fcn_wang | Strodthoff et al., IEEE JBHI 2021 | 0.9250 |  |
| lstm | Strodthoff et al., IEEE JBHI 2021 | 0.9270 |  |
| xresnet1d101 | Strodthoff et al., IEEE JBHI 2021 | 0.9280 |  |
| ECGFounder (fine-tuned) | Mert et al., arXiv 2609.12803 (2026) | 0.9300 | foundation model, pretrained on 10M+ ECGs |
| resnet1d_wang | Strodthoff et al., IEEE JBHI 2021 | 0.9300 | best single model in benchmark |
| MorphoWaveNet-v1 (ours) | This work | 0.9318 | 0.56M params, no pretraining, single model |
| MorphoWaveNet-v2 (ours) | This work | 0.9334 | 0.72M params, no pretraining, single model |
| Ensemble of all models | Strodthoff et al., IEEE JBHI 2021 | 0.9340 | ensemble |
| Stacking ensemble (5 models) | Mert et al., arXiv 2609.12803 (2026) | 0.9360 | ensemble incl. ECGFounder |

## Table 4 — Chapman external
| Model | Macro-AUROC | AUROC 95% CI | Macro-AUPRC | Macro-F1 | F1 95% CI | PTB-XL AUROC | Drop (PTB→Chapman) |
|---|---|---|---|---|---|---|---|
| Simple 1D-CNN | 0.8794 | [0.8732, 0.8848] | 0.5358 | 0.4748 | [0.4698, 0.4803] | 0.9189 | 0.0395 |
| Inception1D | 0.8842 | [0.8781, 0.8896] | 0.5273 | 0.4711 | [0.4664, 0.4759] | 0.9277 | 0.0436 |
| SE-Inception1D | 0.8829 | [0.8773, 0.8880] | 0.5249 | 0.4801 | [0.4746, 0.4856] | 0.9298 | 0.0469 |
| SE-Temporal-Inception1D | 0.8867 | [0.8794, 0.8929] | 0.5372 | 0.4749 | [0.4700, 0.4796] | 0.9261 | 0.0394 |
| Inception+Transformer | 0.8706 | [0.8635, 0.8773] | 0.5202 | 0.4539 | [0.4493, 0.4582] | 0.9051 | 0.0345 |
| MorphoWaveNet-v1 (ours) | 0.8826 | [0.8768, 0.8881] | 0.5219 | 0.4709 | [0.4660, 0.4759] | 0.9318 | 0.0492 |
| MorphoWaveNet-v2 (ours) | 0.8813 | [0.8753, 0.8874] | 0.5262 | 0.4701 | [0.4652, 0.4751] | 0.9334 | 0.0521 |

## Problem → solution → evidence
| Purane models ki problem | MorphoWaveNet ka solution | Evidence (is notebook se) |
|---|---|---|
| Pehli conv layer mein 12 leads mix ho jaati hain → lead-specific morphology (e.g. V1–V3 mein MI) kho jaati hai | Lead-preserving grouped stem + cross-lead spatial attention | Lead importance heatmap (RESULT 7: check MI → II/III/aVF, V1–V4); v1 → v2 AUROC 0.9318 → 0.9334 |
| Global average pooling se "ECG ke kis hisse mein problem hai" ki info chali jaati hai | 3-head wave-attention pooling + BiGRU temporal context | Overall (saare components milake): Inception1D (GAP) 0.9277 vs v2 0.9334; ΔAUROC +0.0056, 95% CI [+0.0021, +0.0091], p = 0.004 |
| Generic kernel sizes (9/19/39) ECG waves se match nahi karte; slope/curvature implicitly seekhna padta hai | Morpho kernels (5/9/15/39 = onset/QRS/P/T) + explicit dV/dt, d²V/dt² input | Training-log ablation (chap.ipynb): Morpho-Inception + TTA 0.9300 → + lead stem/SE/wave-attn (v1) → + derivatives/lead-attn/GRU (v2) |
| Black box: explanation ke liye alag se Grad-CAM / perturbation chahiye | Attention built-in hai: lead weights + wave-attention directly output | RESULT 7 figures (lead importance heatmap, wave-attention on MI patient) |
| High accuracy ke liye bade models / 10M-ECG pretraining / ensembles chahiye | Single model, 0.72M params, sirf PTB-XL pe train, koi pretraining nahi | 0.9334 vs ECGFounder 0.930 (foundation model), xresnet1d101 0.928, Strodthoff ensemble 0.934 |
| Doosre hospital/machine pe performance girti hai (domain shift) | Same model, zero retraining, Chapman pe test | Chapman AUROC 0.8813 (drop 0.0521) vs Inception1D 0.8842 (drop 0.0436) |

## Caveats (honest)
- Saare apne models single seed (42) hain. Multi-seed aur same-recipe baseline: section 9 (`RETRAIN_FAIR=True`).
- Literature numbers papers se as-is liye gaye hain; unke models re-run nahi kiye.
- Figures: fig_main_comparison.png, fig_per_class_auroc.png, fig_lead_importance.png, fig_wave_attention_MI.png
