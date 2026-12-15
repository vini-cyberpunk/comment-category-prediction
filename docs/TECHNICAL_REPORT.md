# Technical Report: Comment Category Prediction

- **Repository:** `comment-category-prediction` (branch `main`)
- **Task:** 4-class imbalanced moderation classification optimized for **Macro F1**
- **Dataset:** `198,000` labeled training comments (`102,000` unlabeled test comments)
- **Primary Architecture:** Two-tier system pairing an offline **Grand Multimodal Ensemble (`0.8826` 5-fold CV / `0.88477` Public LB / `0.87508` Private LB)** with a pure-CPU online serving tier (**`22.38 ms` p50 / `23.86 ms` p95** single-comment latency) with fairness-aware human-review routing.

---

## 1. Executive Summary

Refactoring a single-split notebook baseline (`0.8240` ungrouped validation F1) into a leak-free, modular ML package on `198,000` comments raised 5-fold locked `StratifiedGroupKFold` Macro F1 from **`0.7965`** (`linear_word`) to **`0.8437`** (`classical_stack`), **`0.8692`** (`ultrabert_150m_mm`), **`0.8760`** (`ultrabert_380m_mm`), and **`0.8826` raw (`0.8827` tuned)** on the 11-model `grand_ensemble`. Cross-tier stacking lowered multiclass log-loss from `0.2853` to **`0.1803`**, reduced Expected Calibration Error (10-bin ECE) **9.2x** from `0.0172` (`ultrabert_150m_mm`) to **`0.0019`**, and increased minority Class 3 F1 by **`+10.13` percentage points** (`0.7052` tuned `classical_stack` -> `0.8065` `grand_ensemble`). CV gains transferred tightly to Kaggle unseen splits (**`+0.0389` CV == `+0.0392` Private LB** from `classical_stack` `0.83589` to `grand_ensemble` `0.87508`).

Because deploying four Large Transformers is unsuitable for sub-30 ms CPU moderation APIs, production serving decouples offline batch scoring (`grand_ensemble`) from a serialized pure-CPU `SparseLinearBundle` (`models/serving_bundle.joblib`, `11.69 MB`, `220,213` features) running in `p50 = 22.38 ms` and `p95 = 23.86 ms` behind FastAPI and Streamlit with automated borderline identity-tag review routing.

---

## 2. Problem Formulation, Data Forensics & Validation Contract

Detailed evidence is documented in [ADR-001](adr/001-validation-and-leakage-contract.md) and reproduced in [Notebook 01](../notebooks/01_data_forensics_and_eda.ipynb).

### 2.1 Class Imbalance & Forensic Structure
- **Anonymized Target Classes & Empirical Characterization (`198,000` train rows):**
  Kaggle publishes target `label` strictly as anonymized integers (`0, 1, 2, 3`) without official string names. Forensic slicing on `train.csv` ([ADR-001](adr/001-validation-and-leakage-contract.md), [Notebook 01](../notebooks/01_data_forensics_and_eda.ipynb)) empirically characterizes each class:

  | Class | Train Support (Share) | Empirical Regime, Identity & Lexical Evidence (ADR-001) | `grand_ensemble` OOF (P / R / F1) |
  |---|---:|---|---:|
  | **Class 0** (Standard / Low-Risk) | `114,173` (`57.66%`) | Dominates low-regime threads: `97.92%` of `if_2 == 4`, `87.90%` of `if_2 == 9`, and `100.00%` of `if_2 >= 500`; drops to `6.77%` at `if_2 == 10`. | `0.9842 / 0.9503 / 0.9670` |
  | **Class 1** (Identity-Associated Minority) | `15,918` (`8.04%`) | Strongly tied to identity evaluation: `if_1 > 0` in **`82.98%`** of Class 1 rows and explicit non-`"none"` identity/disability tags in **`78.97%`**; concentrated at `if_2 == 10` (`18.76%` slice share) and `50..499` (`13.81%`). | `0.8212 / 0.8550 / 0.8377` |
  | **Class 2** (Moderated / Flagged Discussion) | `62,440` (`31.54%`) | Dominates elevated moderation regimes: `68.24%` of `if_2 == 10` and `75.22%` of `50 <= if_2 <= 499`, vs. only `1.93%` at `if_2 == 4`. | `0.8964 / 0.9433 / 0.9193` |
  | **Class 3** (Severe / High-Risk Minority) | `5,469` (`2.76%`) | Rarest class; shorter median comment length (**`24.0` words** vs. `35-42` in Classes 0-2), **`if_2 >= 10` in `96.82%`** of rows, and aggressive/violent rhetoric without elevated identity tags (`11.50%` explicit identity tag rate). | `0.8062 / 0.8069 / 0.8065` |

  Under unweighted Macro F1, minority Classes 1 and 3 determine 50% of the overall score despite representing `10.80%` of the corpus.
- **Structural Missingness:** Null values across `race`, `religion`, and `gender` (`73.45%` train; `73.79%` test) align **100.00%** with `if_1 == 0`, encoding an explicit non-evaluated platform state rather than random corruption.
- **Sharp Discrete Regimes (`if_1`, `if_2`) & `post_id` Overlap:** Platform moderation counters exhibit step discontinuities rather than smooth curves (`if_2 == 4`: `97.92%` Class 0; `if_2 == 9`: `87.90%` Class 0; `if_2 == 10`: `6.77%` Class 0 / `68.24%` Class 2 / `18.76%` Class 1 / `6.23%` Class 3). Furthermore, `100.00%` of test rows belong to `post_id` threads observed during training (`45` test threads vs `52` train threads, `PSI = 0.001324`).
- **Train-vs-Test Parity & Perturbations:** Numeric features (`KS <= 0.003472`, `PSI <= 0.000076`) and monthly volumes across `2022-04` to `2024-06` (`PSI = 0.000271`) match across splits; 3-fold adversarial validation (`artifacts/forensics/diversity_audit.json`) measured `OOF ROC-AUC = 0.4991`, confirming zero covariate shift. Approximately `41.70%` of train rows (`41.88%` test) carry synthetic typos (`..`, `,,`, rare 2-5 char insertions, vowelless tokens, space shifts), leaving `3.11%` raw whitespace token-mass OOV (`1.03%` lightly normalized) in test comments.
- **Duplicate Label Noise Floor:** Exact (`4.85%`), normalized (`8.37%`), and canonical noise-stripped (`11.04%`) duplicate comment groups contain conflicting labels within `train`, with `464` test rows matching canonical training texts.

### 2.2 Locked 5-Fold CV Contract
To prevent duplicate leakage across splits while preserving `post_id` traffic priors and temporal parity, all experiments evaluate on an immutable **`StratifiedGroupKFold(n_splits=5, random_state=42)`** grouped on **`canonical_comment_hash`** (`data/processed/train_folds.parquet`, verified via SHA-256 `77f9f55d701b764cc296131011df8e89257594a010e3e2dee82cd8c3231758a7` in [cv_manifest.json](../configs/cv_manifest.json)). Every fold holds exactly `39,600` rows with `< 0.075%` relative class-count deviation and zero group leakage across all three duplicate tiers.

---

## 3. Feature Engineering & Classical ML Progression

Design rationale and rejected ablations are detailed in [ADR-002](adr/002-classical-feature-pipeline-and-calibration.md) and [Notebook 02](../notebooks/02_classical_ml_progression.ipynb).

### 3.1 Leak-Free Feature Contract (`features.py`)
- **`extract_base_features` (Stateless Shared Transform):** Extracts `81` numeric and `7` categorical features shared verbatim across training, validation, test, and real-time CPU serving. Preserves exact `if_1`/`if_2` boundary indicators (`if2_eq_4`, `5_to_8`, `eq_9`, `eq_10`, `50_to_499`, `ge_500`), explicit `<MISSING>` identity states, cyclical hour/weekday encodings, vote/emoticon ratios, and non-destructive stylometric/perturbation counts.
- **`SmoothedOOFTargetEncoder` (Strictly In-Fold):** Fits Bayesian `m`-smoothed (`m=20.0`) multiclass target priors for `post_id_cat`, `if_pair_cat`, `race`, `religion`, and `gender` inside each training fold (`fold != k`) via inner 4-fold `StratifiedGroupKFold`.

### 3.2 Orthogonal Classical Families & Level-2 Stack
Outer-fold OOF predictions are never passed as features between Level-1 models. To capture distinct inductive biases across `198,000` comments:
- **Linear Subword & NB-SVM:** Upgraded Word `(1,3)` + `char_wb (3,5)` TF-IDF combined with bounded continuous and OHE features for `sparse_linear` (`0.8268` tuned) and 1-vs-rest Platt-calibrated `nbsvm` (`0.8337` tuned).
- **Dense Inner-CV GBDT Signals (`gbdt_text_v2`):** Leaf-wise `lightgbm` (`0.8392` tuned), depth-wise CUDA `xgboost` (`0.8395` tuned), and CPU `catboost` (`0.8366` tuned) consume tabular + OOF priors + fold-safe SVD (`32` dims), class-centroid cosine similarities, inner-OOF Logistic/LinearSVC/ComplementNB text scores, and `if_2 == 10` interaction terms.
- **Native-Text CatBoost (`catboost_text`):** Trained on GPU without `gbdt_text_v2` features to break near-collinearity between LightGBM and XGBoost (`r = 0.9977` -> `r = 0.9256-0.9271`), adding `832` unique wins across Level-1 families and raising `classical_stack` from `0.8430` (5 models) to **`0.8437` nested Macro F1** (`0.8426` raw, `0.2258` log-loss, Public LB `0.84669`, Private LB `0.83589`).
- **Rejected Classical Hypotheses:** Temporal sample reweighting (stationary `c0 ~ 0.57`), underscore stripping (`0.28%` rows, no error lift), independent per-regime multipliers (`0.8364 < 0.8437`), and `if_2 == 10` specialist TF-IDF (`0.6016 < 0.6187` Fold-0 gate). Nested outer-CV evaluation of non-linear Level-2 blending (`LogReg + LightGBM`) gained only `+0.0002` F1 (`0.8439`) above linear stacking, confirming the classical lexical ceiling near `~0.844`.

---

## 4. Multimodal Deep Learning Architecture & Engineering

Implementation details are locked in [ADR-003](adr/003-multimodal-deep-learning-and-stacking.md) and visualized in [Notebook 03](../notebooks/03_deep_learning_transformer.ipynb).

### 4.1 Unified Text + Tabular Fusion (`dl_models.py`)
Each backbone wraps a `MultimodalTextTabularClassifier` trained end-to-end across all `5` locked folds on `2xT4` GPUs (`torchrun --nproc_per_node=2`):
1. **Regime-Conditioned Text (`format_multimodal_text`):** Prepends `[META] if1={if_1} if2={if_2} post={post_id} id={id_summary} votes=+{upvote}/-{downvote} [TEXT] {comment}` without altering noisy tokens or touching target labels.
2. **FP32-Safe Tabular Branch:** `FoldTabularPreprocessor` fits OOF encodings, `StandardScaler` (`[-10, 10]` clip), and `<UNK>=0`-initialized embeddings strictly per training fold. `PLRNumericalEmbedding` (`8` periodic frequencies per scalar) computes `sin`/`cos` projections in explicit **FP32** to avoid `fp16` phase overflow, feeding a 2-layer GLU `GatedTabularEncoder` (`tab_dim=256`).
3. **Dual Cross-Modal Fusion & MSD:** `WeightedLastKLayerPooling(k=4)` blends the top four encoder layers, after which `TabularGuidedCrossAttentionPooling` (`4` heads, FP32 logits, `-1e4` masking) and zero-initialized `FiLM` modulation fuse `[text_film, text_cross_emb, tab_emb]` into a 5-branch Multi-Sample Dropout classification head (`p in {0.10..0.30}`), optimized with unweighted Cross-Entropy and AdamW LLRD (`0.95`, `backbone_lr=2e-5`, `head_lr=3e-4`).

### 4.2 Error-Driven Iteration: `UltraBERT-150M` to the Large Orthogonal Trio
Auditing `ultrabert_150m_mm` (`max_len=256`, `epochs=3`, `0.8692` raw F1, `0.2035` log-loss, Public LB `0.87912`, Private LB `0.86853`) in `artifacts/dl/error_analysis_ultrabert_150m.json` isolated three defects:
1. **Tail Truncation Cliff:** Word-length Macro F1 dropped monotonically from `0.8907` (`lt_15` words) to `0.8012` (`ge_100` words; Class 3 F1 `0.5320`). Expanding sequence length to **`max_len=384`** (`99.9965%` train coverage) with **Head+Tail truncation** (`2/3` head + `1/3` tail preserving `[META]` and closing statements) recovered long-comment context.
2. **Late-Epoch Overfitting:** All 5 folds peaked at epochs `1.5-2.0`; Large Trio runs therefore shifted to **`epochs=2`** and **`eval_per_epoch=4`**.
3. **T4 Memory & Precision Safeguards:** Enabled non-reentrant gradient checkpointing (`use_reentrant=False`, freezing unused `pooler`, `ddp_find_unused=False`) fitting `355M-380M` backbones inside `8.2-10.0 GB` VRAM per T4 GPU, cast HF checkpoints unconditionally to FP32 master weights (`model = model.float()`) to resolve `DeBERTa-v3-large` `GradScaler` FP16 gradient unscaling errors, and protected `scheduler.step()` against GradScaler overflow skips.

Training three architecturally distinct Large backbones -- `microsoft/deberta-v3-large` (`0.8756` raw F1, `0.1946` log-loss), `FacebookAI/roberta-large` (`0.8759`, `0.1969`), and `dmis-lab/UltraBERT-380M` (`0.8760`, `0.1999`) -- yielded low cross-tier correlation (`r = 0.8676-0.9320` against classical models) and diverse contextual error coverage.

---

## 5. Grand Multimodal Meta-Stacking, Calibration & Progression

### 5.1 End-to-End Locked 5-Fold CV & Leaderboard Progression

All CV values below are verified directly against `artifacts/dl/grand_ensemble_summary.json` and per-run summaries; Kaggle LB scores reflect verified evaluation submissions.

| Model / Tier | Family / Description | Raw Macro F1 | Nested Macro F1 | Log-Loss | Class 3 F1* | Public LB | Private LB |
|---|---|---:|---:|---:|---:|---:|---:|
| `catboost_text` | Classical L1 (GPU Native Text BoW/BM25) | 0.7896 | 0.7902 | 0.2987 | 0.5752 | -- | -- |
| `linear_word` | Classical L1 (Word 1-2 TF-IDF) | 0.7965 | 0.8082 | 0.2853 | 0.6297 | -- | -- |
| `sparse_linear` | Classical L1 (Word 1-3 + `char_wb` 3-5) **[Online CPU]** | 0.8193 | 0.8268 | 0.2603 | 0.6709 | -- | -- |
| `nbsvm` | Classical L1 (NB-SVM + Platt Calibration) | 0.8189 | 0.8337 | 0.2454 | 0.6881 | -- | -- |
| `catboost` | Classical L1 (Tabular + `gbdt_text` / OOF TE) | 0.8350 | 0.8366 | 0.2347 | 0.6926 | -- | -- |
| `lightgbm` | Classical L1 (Leaf-Wise GBDT + `gbdt_text_v2`) | 0.8379 | 0.8392 | 0.2311 | 0.6978 | 0.83961 | 0.83130 |
| `xgboost` | Classical L1 (Depth-Wise CUDA `hist` + `gbdt_text_v2`) | 0.8381 | 0.8395 | 0.2304 | 0.6987 | -- | -- |
| `classical_stack` | Classical L2 (Regime LogReg over 6 L1 Families) | 0.8426 | 0.8437 | 0.2258 | 0.7052 | 0.84669 | 0.83589 |
| `ultrabert_150m_mm` | DL Multimodal (`UltraBERT-150M`, `len=256`, `ep=3`) | 0.8692 | 0.8691 | 0.2035 | 0.7734 | 0.87912 | 0.86853 |
| `deberta_v3_large_mm` | DL Multimodal (`DeBERTa-v3-large`, `len=384` H+T, `ep=2`) | 0.8756 | 0.8753 | 0.1946 | 0.7917 | -- | -- |
| `roberta_large_mm` | DL Multimodal (`RoBERTa-large`, `len=384` H+T, `ep=2`) | 0.8759 | 0.8757 | 0.1969 | 0.7945 | -- | -- |
| `ultrabert_380m_mm` | DL Multimodal (`UltraBERT-380M`, `len=384` H+T, `ep=2`) | 0.8760 | 0.8764 | 0.1999 | 0.7933 | -- | -- |
| `temp_blend` | L2 Temp-Scaled Convex Blend (5 Families) | 0.8821 | 0.8824 | 0.1807 | 0.8051 | -- | -- |
| `logreg_all` | L2 Regime LogReg (11 L1 Models, 55 Meta-Features) | 0.8825 | 0.8822 | 0.1808 | 0.8063 | -- | -- |
| **`grand_ensemble`** | **`0.65 * logreg_all + 0.35 * temp_blend` [Batch Tier]** | **0.8826** | **0.8827** | **0.1803** | **0.8065** | **0.88477** | **0.87508** |
| *11-Model Oracle* | *Theoretical upper bound across 11 L1 models* | *0.9416* | *--* | *--* | *0.9133* | *--* | *--* |

*\*Class 3 F1 reports nested-tuned values for Classical L1/L2 models (matching ADR-002 production mode) and raw `argmax` for DL and Multimodal Stacker models.*

### 5.2 Calibration Hybrid (`ccp-stack-multimodal`)
`run_multimodal_stacking` (`stacking.py`) builds `float32` out-of-fold meta matrices and combines two fold-safe meta-learners:
- **`logreg_all` (`65%`):** Per-fold `StandardScaler` + `LogisticRegression` (`alpha=50.0` selected via inner CV in all 5 folds) over 55 meta-features (`44` log-odds from all 11 L1 models, `5` entropy/JS-divergence uncertainty terms, `6` context/regime indicators).
- **`temp_blend` (`35%`):** Analytical-gradient `L-BFGS-B` per-family temperatures $T_m \in [0.5, 2.5]$ and simplex weights over `[ultrabert_380m_mm, deberta_v3_large_mm, roberta_large_mm, ultrabert_150m_mm, classical_stack]`, sharpening tree-smoothed `classical_stack` logits ($T \approx 0.72$) while cooling overconfident Transformer probabilities ($T \approx 1.03-1.28$).
- **Calibration Impact:** Cuts 10-bin ECE **9.2x** (`0.0172` on single DL -> **`0.0019`** on `grand_ensemble`), keeping accuracy `0.9365` and yielding only `+0.0001` nested multiplier delta (`0.8826` -> `0.8827`), allowing direct raw `argmax` test export without threshold overfitting. Across perturbation slices, clean (`125,959` rows, `0.8818` F1) and synthetically perturbed (`72,041` rows, `0.8842` F1) inputs remain invariant.

---

## 6. Error Analysis & Identity Subgroup Fairness Audit

Auditing `grand_ensemble` (`artifacts/dl/error_analysis_grand_ensemble.json`, [Notebook 04](../notebooks/04_stacking_error_and_fairness_audit.ipynb)) reveals both where residual errors concentrate and where demographic parity requires operational controls.

- **Residual Confusion Concentration:** Total errors drop to `12,575 / 198,000` (`6.35%`). Leading error pairs remain `0 -> 2` (`4,252` errors / `33.81%`, concentrated inside `if_2 == 10` which exhibits `12.65%` slice error rate vs `0.99%` on `if_2 == 4`), `1 -> 2` (`1,933` / `15.37%`, `+0.0198` F1 leverage), and `2 -> 1` (`1,790` / `14.23%`, `+0.0159` F1 leverage). Across the 6-family comparison (`classical_stack` + 4 DL models + `grand_ensemble`), `classical_stack` still contributes `1,057` unique correct predictions missed by every Transformer.
- **Identity Subgroup Fairness Disparities (`identity_fairness_audit`, `n >= 50`):**
  Non-missing identity mentions exhibit substantially elevated Class-1 false-positive rates (`fpr_c1`: non-Class-1 comments wrongly escalated to Class 1) relative to explicit `"none"` identity annotations:
  - **Race:** `white` **`26.9%`** (`macro_f1 = 0.7135`, `n=5,486`), `black` **`26.1%`** (`macro_f1 = 0.7582`, `n=3,869`) vs. `race=none` **`3.4%`** (`macro_f1 = 0.8688`, `n=39,682`).
  - **Religion:** `muslim` **`25.0%`** (`macro_f1 = 0.7329`, `n=4,930`), `jewish` **`19.8%`** (`macro_f1 = 0.6574`, `n=1,244`) vs. `religion=none` **`3.7%`** (`macro_f1 = 0.8751`, `n=38,249`).
  - **Gender & Disability:** `transgender` **`16.3%`** (`macro_f1 = 0.7939`, `n=622`) vs. `gender=none` **`5.1%`** (`macro_f1 = 0.8666`, `n=36,161`); `disability=True` `4.0%` FPR (`23.3%` Class-1 FNR, `macro_f1 = 0.8056`) vs. `False` `1.6%` (`macro_f1 = 0.8837`).
  - **Missing Attribute Slice (`<MISSING>` / `if_1 == 0`):** Very low Class-1 FPR (`0.51%`, `145,423` rows) paired with **`fnr_c1 = 39.8%`** (`0.3978` on `2,710` Class-1 comments lacking demographic tag evaluation), compared with `10.1%` FPR / `8.8%` FNR on `any_identity_tag`.
- **Deployed & Planned Mitigations:**
  1. *Deployed Online Review Routing (`serving.py`):* Flags borderline identity-tagged `Class 1` / `Class 2` predictions (`top1_top2_margin < 0.25` and `any_identity_tag == 1`) with `review_recommended=true` for human moderation rather than automated Class-1 enforcement.
  2. *Planned Threshold Calibration:* Because `grand_ensemble` probabilities achieve `ECE = 0.0019`, subgroup-specific Class-1 operating thresholds conditioned on `if_1 > 0` / demographic tags can directly trade Class-1 FPR without degrading recall on untagged comments.
  3. *Planned Counterfactual Evaluation & Augmentation:* Future model iterations will incorporate identity-blind counterfactual pairs (substituting neutral identity placeholders into benign counterspeech) to penalize spurious demographic-token shortcuts.

---

## 7. Two-Tier Production Serving Architecture

1. **Tier 1 -- Offline Batch Scoring (`grand_ensemble`):** Combines 4 Transformer models + 7 Classical L1 families via `ccp-stack-multimodal`, delivering peak accuracy (`0.8826` CV, `ECE = 0.0019`) for asynchronous batch audits and leaderboard scoring.
2. **Tier 2 -- Online Real-Time Pure-CPU Service (`serving.py`, `app/`):**
   - `uv run ccp-export-serving-bundle` trains a self-contained `sparse_linear` pipeline on full `train.csv` (`198,000` rows, `220,213` features, `296.61s` laptop CPU fit) using the identical `extract_base_features` + `SmoothedOOFTargetEncoder` + `StandardScaler` + `TfidfVectorizer` code path, exporting **`models/serving_bundle.joblib` (`11.69 MB`)**.
   - Measured single-comment CPU inference latency over `200` end-to-end trials: **`p50 = 22.38 ms`, `p95 = 23.86 ms`** (`mean = 22.63 ms`), with zero GPU dependency.
   - Served via [FastAPI](../app/api.py) (`GET /health`, `POST /predict`, `POST /predict/batch` with strict Pydantic v2 validation and HTTP `503` guidance if unexported), an interactive [Streamlit Workbench](../app/streamlit_app.py), and multi-service [Dockerfile](../Dockerfile) / [docker-compose.yml](../docker-compose.yml).

---

## 8. Engineering Quality, Reproducibility & Limitations

- **Code Quality & CPU-Only CI:** Enforced by `ruff check .` (`E,F,I,W,B,UP,N,SIM,RUF`), `mypy --strict` across all 20 modules under `src/`, and automated offline synthetic `pytest` suites executed on every push/PR in [ci.yml](../.github/workflows/ci.yml) using `uv sync --locked --group dev --extra serving` (no GPU dependencies required in CI).
- **Known Limitations & Future Work:**
  - *Latency vs. Accuracy Trade-off:* The `22.38 ms` CPU bundle achieves `0.8268` CV vs. `0.8826` for the offline `grand_ensemble`. Distilling `grand_ensemble` soft logits into a compact 4-6 layer distilled Transformer (`TinyBERT` / `DeBERTa-v3-xsmall` ONNX CPU INT8) could bridge `~0.03-0.04` F1 within `< 35 ms` CPU budgets.
  - *Oracle Headroom:* An irreducible noise floor of `3.49%` (`6,919` rows) exists where all 11 L1 models miss, consistent with ADR-001 duplicate label disagreements; remaining `~0.059` Oracle headroom lies in ambiguous identity counterspeech and sarcastic political debate requiring moderation policy disambiguation.
