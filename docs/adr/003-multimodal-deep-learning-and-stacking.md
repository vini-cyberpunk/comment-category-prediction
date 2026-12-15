# ADR-003: Multimodal Deep Learning Architecture, Error-Driven Large Trio Iteration, and Grand Meta-Stacking

- **Status:** Accepted (Locked)
- **Date:** 2026-12-16
- **Scope:** Unified Multimodal Transformer + Tabular Architecture, Orthogonal Large Backbone Progression, Cross-Tier Meta-Stacking, Calibration, and Identity Subgroup Fairness Audit
- **Artifacts:**
  - `src/comment_category_prediction/dl_models.py`
  - `src/comment_category_prediction/dl_train.py`
  - `src/comment_category_prediction/dl_cli.py`
  - `src/comment_category_prediction/stacking.py`
  - `src/comment_category_prediction/stacking_cli.py`
  - `src/comment_category_prediction/error_analysis.py`
  - `notebooks/03_deep_learning_transformer.ipynb`
  - `notebooks/04_stacking_error_and_fairness_audit.ipynb`
  - `artifacts/dl/ultrabert_150m_mm_summary.json` (`ultrabert_150m_mm_{oof,test}.npy`)
  - `artifacts/dl/ultrabert_380m_mm_summary.json` (`ultrabert_380m_mm_{oof,test}.npy`)
  - `artifacts/dl/roberta_large_mm_summary.json` (`roberta_large_mm_{oof,test}.npy`)
  - `artifacts/dl/deberta_v3_large_mm_summary.json` (`deberta_v3_large_mm_{oof,test}.npy`)
  - `artifacts/dl/grand_ensemble_summary.json` (`grand_ensemble_{oof,test}.npy`)
  - `artifacts/dl/error_analysis_ultrabert_150m.json`
  - `artifacts/dl/error_analysis_grand_ensemble.json`

---

## 1. Context

ADR-002 locked the Classical Tier at `0.843659` nested 5-fold Macro F1 (`0.225779` Log-Loss, Class 3 F1 `0.705207`) using six Level-1 families under the immutable `StratifiedGroupKFold` split (`configs/cv_manifest.json`, SHA-256 `77f9f55d701b764cc296131011df8e89257594a010e3e2dee82cd8c3231758a7`). Classical error analysis (`artifacts/classical/error_analysis_stack.json`) demonstrated three structural constraints:

1. Lexical n-grams and tree interactions plateaued near `~0.844` CV, leaving a large `0.050958` gap below the 7-model classical Oracle (`0.894617`).
2. `79.34%` of stack errors (`12,232 / 15,417`) occurred inside `if_2 == 10`, driven by quoted speech, sarcasm/irony, violent idioms lacking malicious intent, and target-of-attack attribution across Classes `1`, `2`, and `3`.
3. Disjoint classical and contextual errors implied that fusing pre-trained Transformer backbones with our discrete regime, identity-tag, and fold-safe `post_id` priors could capture both discourse semantics and platform state without leakage.

---

## 2. Unified Multimodal Deep Learning Architecture

`src/comment_category_prediction/dl_models.py` and `dl_train.py` implement a unified multimodal text + tabular classifier runnable identically across single-GPU, CPU, and 2xT4 DistributedDataParallel (`torchrun --nproc_per_node=2`) sessions.

### 2.1 Fold-Safe Tabular Conditioning and Structured Text Prefix
- **Structured Text Serialization (`format_multimodal_text`):** Prepends deterministic, target-free metadata to every raw comment without altering casing, punctuation, or synthetic perturbation tokens:
  `[META] if1={if_1} if2={if_2} post={post_id} id={id_summary} votes=+{upvote}/-{downvote} [TEXT] {comment}`
  where `id_summary` lists active non-`none` `race`/`religion`/`gender` attributes and `disability`, or `none` when absent.
- **Zero-Leakage Tabular Preprocessing (`FoldTabularPreprocessor`):** Inside each outer fold (`fold != k`), fits `SmoothedOOFTargetEncoder` (`smoothing_m=20.0`, inner 4-fold `StratifiedGroupKFold`) and `StandardScaler` over all `BASE_NUMERIC_COLUMNS` + OOF priors, clipping standardized values to `[-10.0, 10.0]`. Categorical vocabularies (`BASE_CATEGORICAL_COLUMNS`: `race`, `religion`, `gender`, `post_id_cat`, `if1_regime_cat`, `if2_regime_cat`, `if_pair_cat`) reserve index `0` for unseen `<UNK>` values with zero-initialized embedding rows (`emb.weight[0].zero_()`).

### 2.2 Neural Fusion Architecture (`MultimodalTextTabularClassifier`)
1. **Backbone & Top-K Layer Mixture (`WeightedLastKLayerPooling(k=4)`):** Loads any `AutoModel` with `output_hidden_states=True` and computes a learnable softmax-weighted average of the last `4` encoder layers to preserve both syntactic lower-top layers and high-level semantic representations (`H` of shape `(B, L, D)`).
2. **Periodic Numerical Embeddings (`PLRNumericalEmbedding`):** Maps each scalar feature $x_j$ through learnable periodic frequencies $f_{j} \in \mathbb{R}^{8}$ (`sin(2*pi*f*x)`, `cos(2*pi*f*x)` -> linear `16 -> 8` -> `SiLU`) executed strictly inside `torch.amp.autocast(..., enabled=False)` in **FP32** to prevent periodic phase overflow under T4 FP16 autocast.
3. **Gated Residual Tabular Encoder (`GatedTabularEncoder`):** Concatenates flattened PLR outputs (`n_num_features * 8`) with `16`-d categorical embeddings, projects to `tab_dim=256`, and refines through two GLU `_GatedResidualBlock` layers with LayerNorm and skip connections to emit `tab_emb` `(B, 256)`.
4. **Dual Cross-Modal Interaction:**
   - **Tabular-Guided Cross-Attention Pooling (`TabularGuidedCrossAttentionPooling`):** Projects `tab_emb` as Query `(B, 1, 256)` attending over token states `H` (`4` heads, `head_dim=64`) with FP32 attention logits and `-1e4` padding masking (avoiding `-inf` NaNs in T4 FP16) -> `text_cross_emb` `(B, 256)`.
   - **FiLM Feature-Wise Modulation:** Applies masked mean pooling over `H` -> `LayerNorm(text_mean)` modulated via zero-initialized `(1 + gamma) * text_mean + beta` (`gamma, beta = film_proj(tab_emb)`) so early training starts from identity pooling and gradually incorporates tabular conditioning -> `text_film` `(B, D)`.
5. **Multi-Sample Dropout Classification Head:** Normalizes concatenated `[text_film, text_cross_emb, tab_emb]` (`LayerNorm` over `D + 512`), averages logits across `5` parallel dropout branches (`p in {0.10, 0.15, 0.20, 0.25, 0.30}`), and outputs 4-class logits.

### 2.3 Optimization, Precision, and DDP Verification
- **Loss Formulation (`compute_multimodal_loss`):** Unweighted 4-class `CrossEntropyLoss()` (`rdrop_alpha=0.0`, `logit_adj_tau=0.0` by default) preserves calibrated posterior probabilities directly on locked CV priors. Optional DDP-safe doubled-batch R-Drop (`torch.cat([x, x], dim=0)`) and Menon logit adjustment remain cleanly parameterized.
- **Differential LLRD (`build_optimizer_param_groups`):** Applies `head_lr = 3e-4` to pooling/PLR/GRN/cross-attention/FiLM/classifier modules and `backbone_lr = 2e-5` with `llrd = 0.95` decay from top to bottom transformer layers and embeddings (supporting BERT/RoBERTa `encoder.layer.N`, DeBERTa `encoder.layer.N`, and ModernBERT/UltraBERT `layers.N` / `transformer_encoder.N`), excluding biases and LayerNorm/RMSNorm parameters from weight decay.
- **2xT4 DDP Integrity:** Uses dynamic batch padding (`pad_to_multiple_of=8`), cosine LR schedule (`6%` warmup), `GradScaler` overflow guard (`scale_after >= scale_before` before `scheduler.step()`), and rank-0 prediction assembly (`deduplicate_indexed_predictions`) keyed by exact dataset `row_pos` with `validate_probability_matrix` assertions before saving `fold_{k}.npz`.

---

## 3. Error-Analysis-Driven Iteration: `UltraBERT-150M` to the Large Orthogonal Trio

The initial 5-fold DDP run (`ultrabert_150m_mm`, `dmis-lab/UltraBERT-150M`, `epochs=3`, `batch_size=16`, `grad_accum=2`, `max_len=256`, `eval_per_epoch=2`, ~`7,963s` / fold on 2xT4) achieved **`0.869228` raw Macro F1** (`0.203507` Log-Loss, `+0.025569` over tuned `classical_stack`). Auditing `artifacts/dl/error_analysis_ultrabert_150m.json` and `ultrabert_150m_mm_summary.json` exposed three concrete bottlenecks that directly shaped the Large Trio configuration:

1. **Long-Comment F1 Cliff (`max_len=256` Tail Truncation):**
   - `error_analysis_ultrabert_150m.json` measured monotone performance degradation with comment length: `lt_15` words (`0.890740` Macro F1, Class 3 `0.843684`) -> `15_to_39` (`0.874066`) -> `40_to_99` (`0.854876`) -> `ge_100` words (`0.801178`, `31,167` rows, Class 3 dropping to `0.532020`).
   - ADR-001 forensics established that `max_len=256` right-truncates `4.43%` of comments (`p95=253` tokens, `p99=276`), discarding closing clauses where insults or violent threats frequently appear.
   - **Fix (`dl_train.py`):** Expanded sequence budget to **`max_len=384`** (`99.9965%` train coverage in ADR-001) combined with **`truncate_token_ids(..., mode="head_tail")`**, keeping `2/3` (`256` tokens: `[META]` prefix + opening argument) and `1/3` (`128` tokens: concluding sentences).
2. **Late-Epoch Overfitting Past Epoch 2.0:**
   - Across all 5 folds of `ultrabert_150m_mm_summary.json`, validation Macro F1 peaked strictly at **`best_epoch = 1.5`** (Folds 0-1, step `3,712`) or **`best_epoch = 2.0`** (Folds 2-4, step `4,950`), with epochs `2.5-3.0` exhibiting validation Log-Loss divergence during training runs.
   - **Fix (`dl_cli.py`):** Switched Large Trio training schedules to **`epochs=2`** with **`eval_per_epoch=4`** (evaluating every `0.25` epoch), capturing peaks reliably at `1.5`, `1.75`, and `2.0` without wasting GPU budget on overfitting epochs.
3. **Calibration Overconfidence (`ECE = 0.017223`):**
   - `error_analysis_ultrabert_150m.json` showed systematic mid-high overconfidence: `[0.70, 0.85)` predicted `0.7839` mean probability at only `0.7188` empirical accuracy (`+0.0652` / `+6.52%` gap), and `[0.85, 0.95)` predicted `0.9112` at `0.8577` accuracy (`+0.0535` / `+5.35%` gap).
   - Rather than adding ad-hoc label smoothing inside backbones, we retained clean CE loss during representation learning and corrected temperature scaling explicitly in the Level-2 multimodal stacker (`fit_oof_temp_scaled_blend`).
4. **Memory, Precision, and Architectural Diversity on 2xT4 (15 GB VRAM/GPU):**
   - Added **non-reentrant gradient checkpointing** (`enable_backbone_gradient_checkpointing` with `use_reentrant=False`, `use_cache=False`) and froze unused `backbone.pooler` weights (`ddp_find_unused=False`), enabling `355M-380M` Large transformers at `max_len=384` to train comfortably within T4 memory (`8,229-9,975 MB` peak VRAM).
   - Added **unconditional FP32 master-weight casting** (`model = model.float()` in `load_hf_backbone`) after HuggingFace `microsoft/deberta-v3-large` loaded half-precision parameter buffers that triggered PyTorch `ValueError: Attempting to unscale FP16 gradients` inside `GradScaler`.
   - Trained three distinct backbone architectures and tokenizers (`dmis-lab/UltraBERT-380M` at `0.876034` raw F1, `FacebookAI/roberta-large` BPE at `0.875930` raw F1, and `microsoft/deberta-v3-large` disentangled SentencePiece at `0.875554` raw F1), reducing pairwise transformer probability correlation to `r = 0.9667-0.9797` and cross-tier correlation against classical models to `r = 0.8676-0.9320`.

*(Telemetry note: Per-fold Kaggle `fold_metadata` for the three Large Trio runs confirms `world_size=2`, `gradient_checkpointing=true`, `eval_per_epoch=4` checkpoints at epochs `1.5`/`1.75`/`2.0`, `peak_vram_mb` `8,229-9,975 MB`, and `2-7` guarded `GradScaler` overflow skips per fold; top-level `hyperparameters` in those three summary JSONs reflects local `ccp-train-dl` CLI defaults during cached-fold OOF assembly.)*

---

## 4. Grand Multimodal Meta-Stacker (`ccp-stack-multimodal`)

`run_multimodal_stacking` (`src/comment_category_prediction/stacking.py`) combines all completed DL models and classical Level-1 families inside strict 5-fold CV alignment (`cv_manifest_sha256` verified) via two complementary Level-2 meta-learners built on `float32` feature matrices (`gc.collect()` between stages to keep host RAM overhead minimal):

1. **Regime-Aware Level-2 Logistic Regression (`logreg_all`, 65% Hybrid Weight):**
   - Fits per-fold `StandardScaler` + regularized `LogisticRegression` over **55 meta-features**: `44` row-centered clipped log-odds from **11 independent Level-1 models** (4 DL + 7 classical L1), `5` cross-model uncertainty/disagreement metrics (`stack_mean_model_entropy`, `stack_ensemble_entropy`, `stack_js_divergence`, `stack_pairwise_argmax_disagreement`, `stack_mean_top1_top2_margin`), and `6` context indicators (`if2_eq_10`, `if2_eq_4`, `if1_gt_0`, `word_len_log1p`, `any_identity_tag`, `has_perturbation`).
   - Inner 4-fold Log-Loss tuning (`alpha_grid = [0.1, 0.5, 1.0, 5.0, 20.0, 50.0]`) selected **`alpha = 50.0` in all 5 outer folds**, yielding `0.882476` raw Macro F1 and `0.180769` Log-Loss.
2. **Temperature-Scaled Convex Blend (`temp_blend`, 35% Hybrid Weight):**
   - Fits per-family positive temperatures $T_m \in [0.5, 2.5]$ and convex simplex weights ($\sum_m w_m = 1$) via analytical-gradient `L-BFGS-B` strictly inside each outer training fold over the **5 distinct families** (`ultrabert_380m_mm`, `deberta_v3_large_mm`, `roberta_large_mm`, `ultrabert_150m_mm`, `classical_stack`), achieving `0.882110` raw Macro F1 and `0.180727` Log-Loss.
   - Across all 5 folds, optimization automatically learned meaningful calibration roles: sharpening conservative tree-heavy `classical_stack` ($T \in [0.7187, 0.7313]$, $w \in [9.50\%, 10.97\%]$) while softening Transformer logits ($T \in [1.0063, 1.3011]$) with largest weight on the Large Trio (`ultrabert_380m_mm` `31.19-32.38%`, `deberta_v3_large_mm` `25.57-27.10%`, `roberta_large_mm` `17.04-18.59%`) and `ultrabert_150m_mm` (`13.09-15.79%`).
3. **Calibrated Hybrid & Decision Rule (`grand_ensemble`):**
   - Combining `0.65 * logreg_all + 0.35 * temp_blend` reaches **`0.882627` raw Macro F1** and **`0.180316` Log-Loss**, outperforming both constituent meta-learners, equal-weight probability averaging (`0.882262` F1 / `0.181673` Log-Loss), and the best individual DL model (`+0.006593` Macro F1 and `-0.019585` Log-Loss over `ultrabert_380m_mm`).
   - **Near-Optimal Calibration (`ECE = 0.001867`):** `error_analysis_grand_ensemble.json` confirms a **9.2x reduction in ECE** relative to single `ultrabert_150m_mm` (`0.017223 -> 0.001867`), with `[0.70, 0.85)` gap cut to `+0.0155` and `[0.85, 0.95)` gap cut to `+0.0046`. Because nested threshold tuning shifted Macro F1 by only **`+0.000098`** (`0.882725`), **raw `argmax` is locked for test inference** (`used_consensus_multipliers=false` in `submissions/grand_multimodal_ensemble.csv`) to prevent test threshold variance.
   - **Why Non-Linear Tree Meta-Stacking Was Rejected:** Prior Classical Tier validation showed `LogReg + LightGBM` Level-2 stacking added only `~0.0002` Macro F1 over regularized linear stacking while demanding heavier tree memory on laptop CPUs. Keeping `logreg_all + temp_blend` in `float32` delivers superior convexity, smooth probability calibration, and fast single-machine execution (`1,789.59s` full 5-fold meta-fit + evaluation + nested checks).

---

## 5. Verified 5-Fold Progression and Identity Subgroup Fairness Audit

### 5.1 End-to-End Locked 5-Fold Progression (198,000 Rows)

Numbers below come directly from `artifacts/dl/*_summary.json` and `artifacts/dl/grand_ensemble_summary.json`:

| Model / Tier | Family / Scope | Raw F1 | Nested F1 | Log-Loss | Accuracy | Class 0 F1 | Class 1 F1 | Class 2 F1 | Class 3 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `catboost_text` | Classical L1 (Native Text) | 0.789593 | 0.790243 | 0.298726 | 0.901687* | 0.957945* | 0.763806* | 0.864021* | 0.575198* |
| `linear_word` | Classical L1 (Word TF-IDF) | 0.796536 | 0.808236 | 0.285253 | 0.906439* | 0.958249* | 0.772835* | 0.872124* | 0.629735* |
| `sparse_linear` | Classical L1 (Word + `char_wb`) | 0.819254 | 0.826835 | 0.260307 | 0.914747* | 0.960680* | 0.789381* | 0.886411* | 0.670870* |
| `nbsvm` | Classical L1 (NB-SVM + Platt) | 0.818912 | 0.833735 | 0.245391 | 0.916303* | 0.961345* | 0.798137* | 0.887331* | 0.688128* |
| `catboost` | Classical L1 (Tabular + SVD/OOF) | 0.835002 | 0.836618 | 0.234727 | 0.918328* | 0.961556* | 0.800024* | 0.892328* | 0.692561* |
| `lightgbm` | Classical L1 (Leaf-Wise GBDT) | 0.837896 | 0.839207 | 0.231149 | 0.919343* | 0.962171* | 0.802899* | 0.893949* | 0.697809* |
| `xgboost` | Classical L1 (Depth-Wise GBDT) | 0.838065 | 0.839530 | 0.230355 | 0.919616* | 0.962189* | 0.803004* | 0.894241* | 0.698686* |
| `classical_stack` | Classical L2 (6-Model LogReg) | 0.842647 | 0.843659 | 0.225779 | 0.922136* | 0.963204* | 0.808032* | 0.898192* | 0.705207* |
| `ultrabert_150m_mm` | DL (UltraBERT-150M, len 256) | 0.869228 | 0.869089 | 0.203507 | 0.931045 | 0.964217 | 0.827201 | 0.912085 | 0.773409 |
| `deberta_v3_large_mm` | DL Large Trio (DeBERTa-v3-L) | 0.875554 | 0.875314 | 0.194612 | 0.932879 | 0.965167 | 0.830499 | 0.914832 | 0.791720 |
| `roberta_large_mm` | DL Large Trio (RoBERTa-Large) | 0.875930 | 0.875723 | 0.196915 | 0.932545 | 0.964667 | 0.830225 | 0.914379 | 0.794451 |
| `ultrabert_380m_mm` | DL Large Trio (UltraBERT-380M) | 0.876034 | 0.876376 | 0.199901 | 0.933348 | 0.964932 | 0.830600 | 0.915294 | 0.793311 |
| `temp_blend` | L2 Temp-Scaled Convex (5 Fam.) | 0.882110 | 0.882380 | 0.180727 | 0.936333 | 0.966808 | 0.837279 | 0.919227 | 0.805125 |
| `logreg_all` | L2 Regime LogReg (11 Models) | 0.882476 | 0.882195 | 0.180769 | 0.936389 | 0.966973 | 0.837592 | 0.919001 | 0.806337 |
| **`grand_ensemble`** | **0.65 LogReg + 0.35 TempBlend** | **0.882627** | **0.882725** | **0.180316** | **0.936490** | **0.966960** | **0.837745** | **0.919261** | **0.806543** |
| *11-Model Oracle* | *Upper bound (11 L1 models)* | *0.941597* | *--* | *--* | *0.965056* | *0.978734* | *0.916672* | *0.957661* | *0.913319* |

*\*Classical model accuracy and per-class F1 columns report nested-tuned values (their production decision mode in ADR-002); all DL and Grand Multimodal columns report raw `argmax`.*

- **Minority Class 3 Leap:** Moving from `classical_stack` (`0.705207` tuned / `0.702166` raw) to `grand_ensemble` (`0.806543` raw) raised severe-toxicity Class 3 F1 by **`+10.13` percentage points (`+0.101336`)** (`+10.44` pts vs. raw `classical_stack`), while Class 1 rose **`+2.97` pts** (`0.808032 -> 0.837745`).
- **Perturbation Resilience:** On `grand_ensemble`, clean comments (`125,959` rows) score `0.881756` raw Macro F1 (`0.183238` Log-Loss) and perturbed comments (`72,041` rows) score **`0.884236` raw Macro F1** (`0.175207` Log-Loss). Long comments (`ge_100` words) improve from `0.781973` (`classical_stack`) -> `0.801178` (`ultrabert_150m_mm`) -> **`0.823593` (`grand_ensemble`)**, with Class 3 on `ge_100` lifting from `0.477905` -> `0.532020` -> `0.601626`.

### 5.2 Identity Subgroup Fairness Audit and Production Mitigation

Evaluating `identity_fairness_audit` (`artifacts/dl/error_analysis_grand_ensemble.json`, minimum slice `n >= 50`) exposes substantial demographic false-positive disparity on identity-attack Class 1 despite strong global Macro F1 (`0.882627`):

- **Overall Identity Presence (`any_identity_tag` vs. `no_identity_tag`):**
  - `any_identity_tag` (`33,509` rows): `macro_f1 = 0.827334`, `error_rate = 11.78%`, **`fpr_class_1 = 0.101246` (`10.12%`)**, `fnr_class_1 = 0.087908`.
  - `no_identity_tag` (`164,491` rows): `macro_f1 = 0.850820`, `error_rate = 5.25%`, **`fpr_class_1 = 0.005238` (`0.52%`)**, `fnr_class_1 = 0.359319`.
- **Subgroup Disparities Across Attributes (Class-1 FPR):**
  - **Race:** `white` (`26.91%` Class-1 FPR, `n=5,486`, `macro_f1 = 0.713451`) and `black` (`26.13%` Class-1 FPR, `n=3,869`, `macro_f1 = 0.758205`) suffer **~7.7-7.9x higher Class-1 false-positive rate** than `race=none` (`3.40%` FPR, `n=39,682`, `macro_f1 = 0.868763`) and >50x higher than `<MISSING>` (`0.51%` FPR).
  - **Religion:** `muslim` (`25.00%` FPR, `n=4,930`, `macro_f1 = 0.732912`), `jewish` (`19.79%` FPR, `n=1,244`, `macro_f1 = 0.657363`), and `atheist` (`14.19%` FPR, `n=219`) contrast sharply with `religion=none` (`3.71%` FPR, `n=38,249`, `macro_f1 = 0.875070`).
  - **Gender:** `transgender` (`16.33%` FPR, `n=622`, `macro_f1 = 0.793918`) and `other` (`10.08%` FPR, `n=208`) exceed `gender=female` (`7.05%`), `gender=male` (`6.47%`), and `gender=none` (`5.07%`).
  - **Disability:** `disability=True` (`3.97%` FPR, `fnr_class_1 = 23.35%`, `n=2,743`, `macro_f1 = 0.805577`) lags `disability=False` (`1.60%` FPR, `macro_f1 = 0.883719`).
- **Root Cause & Error Concentration:** Overall error pairs are dominated by `0->2` (`4,252` errors / `33.81%`, concentrated in `if_2 == 10`), `1->2` (`1,933` / `15.37%`, `+0.019836` Macro-F1 gain), and **`2->1` (`1,790` / `14.23%`, `+0.015933` Macro-F1 gain)** -- benign or general-toxicity discussions mentioning marginalized or demographic terms (e.g., `"black"`, `"white"`, `"Muslim"`, `"Jewish"`, `"transgender"`) trigger elevated `if_1 > 0` identity cues and spurious Class-1 attribution.
- **Production Mitigation Strategy:**
  1. **Subgroup-Calibrated Operating Thresholds:** Because `grand_ensemble` probabilities are well calibrated (`ECE = 0.001867`), apply separate Class-1 decision thresholds / asymmetric cost multipliers when identity attributes are active (`any_identity_tag` / `if_1 > 0`) to constrain `fpr_class_1` without compromising recall on untagged comments.
  2. **Uncertainty & Disagreement Routing (Human-in-the-Loop):** Route identity-tagged predictions falling in the uncertain band (`max(p) < 0.85` or `1 <-> 2` top-2 probability margin `< 0.25` with high `stack_js_divergence`) to human moderators before automated Class-1 enforcement.
  3. **Counterfactual & Neutral-Identity Data Augmentation (Future Model Cycle):** Penalize spurious `2 -> 1` predictions on non-attack identity counterspeech via subgroup-balanced loss weighting or counterfactual token substitution during fine-tuning.

---

## 6. Reproducible Execution

```bash
# Train Large Trio backbones on 2xT4 DDP (e.g. Fold 0..4 with Head+Tail 384 and gradient checkpointing)
torchrun --nproc_per_node=2 -m comment_category_prediction.dl_cli \
  --backbone microsoft/deberta-v3-large \
  --run-name deberta_v3_large_mm \
  --epochs 2 --eval-per-epoch 4 --max-len 384 --truncation-mode head_tail \
  --gradient-checkpointing --folds 0,1,2,3,4

# Assemble cached DL folds into OOF/test arrays and summary JSON
uv run ccp-train-dl --run-name deberta_v3_large_mm

# Fit Grand Multimodal Meta-Stacker (65% LogReg over 11 L1 + 35% Temp-Scaled Blend over 5 families)
uv run ccp-stack-multimodal \
  --export-submission submissions/grand_multimodal_ensemble.csv \
  --raw-argmax-submission

# Generate full error analysis and identity fairness audit report
uv run ccp-error-analysis \
  --models classical_stack=artifacts/classical/classical_stack_oof.npy,ultrabert_150m=artifacts/dl/ultrabert_150m_mm_oof.npy,roberta_large=artifacts/dl/roberta_large_mm_oof.npy,ultrabert_380m=artifacts/dl/ultrabert_380m_mm_oof.npy,deberta_v3_large=artifacts/dl/deberta_v3_large_mm_oof.npy,grand_ensemble=artifacts/dl/grand_ensemble_oof.npy \
  --primary grand_ensemble \
  --decision-mode raw \
  --output artifacts/dl/error_analysis_grand_ensemble.json
```
