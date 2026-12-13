# ADR-002: Classical Feature Pipeline, Independent Level-1 Families, and Regime-Aware Stacking

- **Status:** Accepted (Locked)
- **Date:** 2026-12-14
- **Scope:** Classical Feature Pipeline, Orthogonal Level-1 Models, Level-2 Stacking, Calibration, and Error Analysis
- **Artifacts:**
  - `src/comment_category_prediction/features.py`
  - `src/comment_category_prediction/compat.py`
  - `src/comment_category_prediction/metrics.py`
  - `src/comment_category_prediction/classical_models.py`
  - `src/comment_category_prediction/classical_cli.py`
  - `src/comment_category_prediction/stacking.py`
  - `src/comment_category_prediction/stacking_cli.py`
  - `src/comment_category_prediction/error_analysis.py`
  - `src/comment_category_prediction/error_analysis_cli.py`
  - `notebooks/02_classical_ml_progression.ipynb`
  - `artifacts/classical/classical_benchmark_summary.json` (7 Level-1 `*_oof.npy` and `*_test.npy` matrices)
  - `artifacts/classical/classical_stack_summary.json` (`classical_stack_oof.npy`, `classical_stack_test.npy`)
  - `artifacts/classical/error_analysis_stack.json`
  - `artifacts/forensics/diversity_audit.json`

---

## 1. Context

The validation contract (ADR-001) established an immutable 5-fold `StratifiedGroupKFold` split (`data/processed/train_folds.parquet`, SHA-256 `77f9f55d701b764cc296131011df8e89257594a010e3e2dee82cd8c3231758a7`) and documented four failure modes in the archived baseline (`notebooks/archive/23f3002456-notebook-t12026.ipynb`):
1. Coarse binning collapsed discrete `if_1`/`if_2` regimes (`if_2 == 9` at 87.90% Class 0 merged with `if_2 == 10` at 6.77% Class 0 / 68.24% Class 2) and discarded `post_id` despite 100.00% train/test overlap.
2. Destructive preprocessing stripped punctuation, URLs, digits, casing, single-character tokens, and English stopwords (removing pronouns and negations such as `not`, `no`, `you`, `they`), leaving bag-of-words features exposed to the ~41.7% synthetic perturbation rate.
3. Unsynchronized train/validation preprocessing introduced `sentence_count_log` skew and ad-hoc winsorization.
4. `class_weight="balanced"` distorted multiclass probability calibration, and wide sparse LightGBM inputs incurred severe CPU overhead.

Adversarial validation (`artifacts/forensics/diversity_audit.json`, 3-fold ROC-AUC `0.499081`) further confirmed train and test are distributionally indistinguishable, while test OOV analysis showed raw-whitespace token-mass OOV dropping from `3.1131%` (`70.15%` of rows) to `1.0329%` (`41.48%` of rows) under light normalization, reinforcing subword `char_wb` modeling alongside raw unigram/ngram preservation.

---

## 2. Architectural Decisions

### 2.1 Unified Stateless + Fold-Safe Feature Pipeline
- **Stateless Row Transform (`extract_base_features`):** Shared identically across training, validation, test, and single-row serving (`src/comment_category_prediction/features.py`, 81 numeric and 7 categorical features).
  - Preserves raw `if_1`, `if_2`, `log1p` transforms, interaction ratios (`if_1 / (if_2 + 1)`), discrete regime indicators (`if2_eq_4`, `if2_5_to_8`, `if2_eq_9`, `if2_eq_10`, `if2_11_to_19`, `if2_20_to_49`, `if2_50_to_499`, `if2_ge_500`), and joint discrete state categories (`if_pair_cat`).
  - Represents structural nulls in `race`, `religion`, and `gender` explicitly as `"<MISSING>"` (100.00% aligned with `if_1 == 0`) alongside `identity_tag_count` and `any_identity_tag`.
  - Computes non-destructive stylometrics (fixing `sentence_count_log1p = log1p(sentence_count)`) and perturbation counters (`double_dot_count`, `double_comma_count`, `vowelless_2_6_count`).
- **Fold-Safe Bayesian OOF Target Encoding (`SmoothedOOFTargetEncoder`):** Fits `m`-smoothed (`m=20.0`) multiclass priors for `post_id_cat`, `if_pair_cat`, `race`, `religion`, and `gender` strictly inside each outer training fold (`fold != k`) using an inner 4-fold `StratifiedGroupKFold`.

### 2.2 Independent Level-1 Model Families
To preserve cross-family diversity for Level-2 stacking and downstream Transformer blending, **outer-fold OOF predictions are never passed as features between Level-1 families**:

1. **Sparse Linear Family (`linear_word`, `sparse_linear`):**
   - Conditioned bounded numeric features (`LINEAR_BOUNDED_NUMERIC_COLUMNS`, standardized and clipped to `[-10, 10]`) + OHE categoricals + TF-IDF with unweighted `LogisticRegression(solver="lbfgs", alpha=0.5)` via `compat.make_logistic_regression`.
   - `linear_word` isolates Word `(1, 2)` TF-IDF (`80,000` features), while the upgraded `sparse_linear` expands to Word `(1, 3)` (`max_features=120_000`) + `char_wb (3, 5)` (`max_features=100_000`) for subword robustness against typos and random token insertions. `SparseLinearBundle` also serves as the sub-25 ms CPU inference path.
2. **Naive Bayes SVM (`nbsvm`):**
   - Fits 1-vs-rest smoothed Naive Bayes log-count ratios $r_c = \log((p_c / \lVert p_c \rVert_1) / (q_c / \lVert q_c \rVert_1))$ strictly inside each outer training fold on Word `(1, 3)` + `char_wb (3, 5)` TF-IDF, multiplies sparse TF-IDF columns by $r_c$, concatenates scaled numeric and OHE categoricals, and calibrates `LinearSVC(C=0.25)` via group-aware 3-fold sigmoid Platt scaling (`compat.make_calibrated_classifier`), normalized to a valid 4-class probability simplex.
3. **Shared GBDT Dense Text Representation (`gbdt_text_v2`) + Interactions:**
   - Computed once per outer fold strictly on `fold != k` texts (`checkpoints/gbdt_text_v2/`) using Word `(1, 2)` (`80,000`) + `char_wb (3, 4)` (`60,000`) TF-IDF:
     - `TruncatedSVD(n_components=32)` dense components.
     - Inner 4-fold `StratifiedGroupKFold` `LogisticRegression` probabilities + row-centered log-odds (`8` features), `LinearSVC` 4-class margins (`4` features), and separate Word and `char_wb` `ComplementNB` probabilities (`8` features).
     - Fold-fit L2-normalized class-centroid cosine similarities (`4` features: inner-OOF for training rows, full-fold centroids for validation/test rows).
   - `build_gbdt_interaction_features` adds explicit uncertainty and `if_2 == 10` boundary interactions: `if2_eq_10_x_inner_lr_c0`, `if2_eq_10_x_inner_lr_c2`, `if2_eq_10_x_c2_minus_c0`, `if2_eq_10_x_word_len_log1p`, `inner_lr_entropy`, `inner_lr_top1_top2_margin`, and `cnb_word_char_c2_diff`.
4. **Leaf-Wise and Depth-Wise Tree Boosters (`lightgbm`, `xgboost`, `catboost`):**
   - `lightgbm` (GPU): `num_leaves=63`, `min_child_samples=50`, `colsample_bytree=0.65`, `reg_alpha=1.0`, `reg_lambda=5.0`, consuming tabular + OOF encodings + `gbdt_text_v2` + interactions, early-stopped via `compat.fit_lgbm_early_stopping`.
   - `xgboost` (CUDA `hist`): depth-wise trees (`max_depth=6`, `learning_rate=0.04`, `subsample=0.8`, `colsample_bytree=0.7`, `colsample_bylevel=0.6`, `reg_alpha=1.0`, `reg_lambda=5.0`, `enable_categorical=True`, `early_stopping_rounds=60`) on the identical `gbdt_text_v2` feature frame.
   - `catboost` (CPU): ordered boosting with native categoricals (`post_id_cat`, `race`, `religion`, `gender`, `if1_regime_cat`, `if2_regime_cat`, `if_pair_cat`) + tabular + OOF encodings + `gbdt_text`.
5. **Non-Redundant Native-Text CatBoost (`catboost_text`):**
   - Trained on GPU with native categoricals, tabular features, and OOF target encodings plus CatBoost's online BoW/BM25/NaiveBayes `text_features=["comment_raw"]` **without** `gbdt_text_v2` features. Omitting shared inner-CV linear text features breaks error correlation with `lightgbm` and `xgboost` (`r = 0.9256–0.9271` vs. `0.9977` between LightGBM and XGBoost).

### 2.3 Regime-Aware Level-2 Stacking and Nested Calibration
- `stacking.py` (`ccp-stack-classical`) stacks 6 Level-1 families (`sparse_linear`, `nbsvm`, `lightgbm`, `xgboost`, `catboost`, `catboost_text`) using **35 out-of-fold meta-features**:
  - 24 row-centered clipped log-odds ($\log(\text{clip}(p, 10^{-6}, 1 - 10^{-6}))$, centered per row/model).
  - 5 cross-model uncertainty/disagreement summaries (`stack_mean_model_entropy`, `stack_ensemble_entropy`, `stack_js_divergence`, `stack_pairwise_argmax_disagreement`, `stack_mean_top1_top2_margin`).
  - 6 stateless regime/context flags (`if2_eq_10`, `if2_eq_4`, `if1_gt_0`, `word_len_log1p`, `any_identity_tag`, `has_perturbation`).
- Each outer fold fits `StandardScaler` + `LogisticRegression` with `alpha` selected strictly inside the remaining 4 training folds minimizing multiclass Log-Loss (`alpha_grid = [0.1, 0.5, 1.0, 5.0, 20.0, 50.0]`; selected fold alphas: `[20.0, 20.0, 5.0, 0.5, 5.0]`).
- Positive class multipliers $w = (1, w_1, w_2, w_3)$ for Macro F1 optimization are always fit strictly via outer nested CV (`nested_oof_multiplier_tuning`), producing consensus multipliers `[1.0, 1.297634, 1.116627, 1.595858]` on the Level-2 stack.

---

## 3. Verified 5-Fold OOF and Leaderboard Results

### 3.1 Level-1 and Level-2 Locked 5-Fold Progression (198,000 Rows)
All OOF metrics below come directly from `artifacts/classical/classical_benchmark_summary.json` and `artifacts/classical/classical_stack_summary.json`:

| Model | Tier | Raw Macro F1 | Nested Macro F1 | Delta F1 | Log-Loss | Nested Acc | Class 0 F1 | Class 1 F1 | Class 2 F1 | Class 3 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `catboost_text` | L1 | 0.789593 | 0.790243 | +0.000650 | 0.298726 | 0.901687 | 0.957945 | 0.763806 | 0.864021 | 0.575198 |
| `linear_word` | L1 | 0.796536 | 0.808236 | +0.011700 | 0.285253 | 0.906439 | 0.958249 | 0.772835 | 0.872124 | 0.629735 |
| `sparse_linear` | L1 | 0.819254 | 0.826835 | +0.007581 | 0.260307 | 0.914747 | 0.960680 | 0.789381 | 0.886411 | 0.670870 |
| `nbsvm` | L1 | 0.818912 | 0.833735 | +0.014823 | 0.245391 | 0.916303 | 0.961345 | 0.798137 | 0.887331 | 0.688128 |
| `catboost` | L1 | 0.835002 | 0.836618 | +0.001616 | 0.234727 | 0.918328 | 0.961556 | 0.800024 | 0.892328 | 0.692561 |
| `lightgbm` | L1 | 0.837896 | 0.839207 | +0.001311 | 0.231149 | 0.919343 | 0.962171 | 0.802899 | 0.893949 | 0.697809 |
| `xgboost` | L1 | 0.838065 | 0.839530 | +0.001465 | 0.230355 | 0.919616 | 0.962189 | 0.803004 | 0.894241 | 0.698686 |
| **`classical_stack`** | **L2** | **0.842647** | **0.843659** | **+0.001012** | **0.225779** | **0.922136** | **0.963204** | **0.808032** | **0.898192** | **0.705207** |

- **Level-2 Gain vs. Best Level-1 (`xgboost`):** `+0.004129` nested Macro F1 (`+0.004582` raw Macro F1), `+0.006521` Class 3 F1 (`0.698686 -> 0.705207`), and `-0.004576` Log-Loss (`0.230355 -> 0.225779`).
- **Perturbation Robustness (`error_analysis_stack.json`):** Across `125,959` clean rows vs. `72,041` perturbed rows, the Level-2 stack achieves `0.842595` Macro F1 (`7.9161%` error rate) on clean comments and `0.845585` Macro F1 (`7.5596%` error rate) on perturbed comments, confirming zero degradation under synthetic typos/noise injections.
- **CPU Serving Latency (`sparse_linear`, 200 single-row trials):** `p50 = 20.179 ms`, `p95 = 21.452 ms`, `mean = 20.429 ms`, `max = 31.144 ms`.
- **Archived Baseline Reference:** The archived single-split notebook (`notebooks/archive/23f3002456-notebook-t12026.ipynb`) reported `0.8240` Macro F1 (`0.66` Class 3 F1); on the stricter duplicate-grouped 5-fold split, `classical_stack` reaches `0.843659` (`0.705207` Class 3 F1).

### 3.2 Verified Kaggle Leaderboard Progression

| Submission Tier | Public LB Macro F1 | Private LB Macro F1 |
|---|---:|---:|
| Single LightGBM baseline | 0.83961 | 0.83130 |
| 3-Family Blend baseline | 0.83848 | 0.83417 |
| **6-Model Level-2 Classical Stack (`classical_stack`)** | **0.84669** | **0.83589** |

---

## 4. Error Analysis and Tested-and-Rejected Hypotheses

All post-stacking diagnostics below are grounded in `artifacts/classical/classical_stack_summary.json` and `artifacts/classical/error_analysis_stack.json` alongside controlled offline ablation checks.

### 4.1 Why `catboost_text` Improved the 6-Model Stack Despite `0.7902` Standalone F1
- Across the three `gbdt_text`/`gbdt_text_v2` tree models, OOF probability Pearson correlation approaches colinearity: `lightgbm` vs. `xgboost` reaches `r = 0.997708` (`99.21%` argmax agreement), and both correlate at `0.993835–0.994811` with `catboost`.
- Training `catboost_text` directly on native string `text_features` without `gbdt_text_v2` inputs lowered pairwise probability correlation to `r = 0.924560` (`sparse_linear`), `0.925628` (`lightgbm`), `0.927125` (`xgboost`), `0.929198` (`catboost`), and `0.936901` (`nbsvm`), with `4.23%–5.13%` argmax disagreement.
- In `error_analysis_stack.json`, `catboost_text` contributed **828 unique correct predictions** (`423` Class 2, `202` Class 1, `108` Class 0, `95` Class 3) missed by every other compared model (and `832` unique wins across the 6 Level-1 models alone). Adding `catboost_text` to the 5-model Level-2 stack raised 5-fold nested Macro F1 from `0.8430` to `0.8437` (`0.843659`, `+0.0007`).

### 4.2 Error Concentration, Calibration, and Oracle Headroom
- **Global Errors & Calibration (`error_analysis_stack.json`):** `15,417` total nested-tuned errors out of `198,000` rows (`7.7864%` error rate; `ECE = 0.002005`). Among raw-argmax predictions (`15,355` errors), `82.27%` of rows (`162,903`) have top confidence `p >= 0.85` with only `2.5512%` error rate (`4,156` errors), while **`72.93%` (`~73%`) of errors (`11,199`) occur on uncertain rows (`p < 0.85`, `35,097` rows)**—and `71.9%` of misclassified comments rank the true label as 2nd-highest probability (yielding an `oracle_upper_bound` of `0.8925` across Level-1 families and `0.894617` across all 7 tracked models in `error_analysis_stack.json`).
- **`if_2 == 10` Bottleneck:** `12,232` of the `15,417` stack errors (**`79.34%`**; consistent with `12,221 / 15,413` on raw-stack checkpoints) occur inside the `if_2 == 10` regime (`80,693` rows, `15.1587%` error rate, `0.440597` Log-Loss), whereas `if_2 == 4` (`91,726` rows) has a `1.3388%` error rate (`1,228` errors, `0.041815` Log-Loss).
- **Top Confusion Pairs by Count and Macro-F1 Leverage:**
  - `0 -> 2`: `4,673` errors (`30.31%` of all errors, `+0.013799` estimated Macro-F1 gain).
  - `1 -> 2`: `2,324` errors (`15.07%`, `+0.023970`).
  - `2 -> 1`: `2,276` errors (`14.76%`, `+0.019964`).
  - `2 -> 0`: `1,732` errors (`11.23%`, `+0.005552`).
  - `3 -> 2`: `1,087` errors (`7.05%`, `+0.030660` — single largest Macro-F1 leverage pair).

### 4.3 Tested-and-Rejected Hypotheses
Four additional hypotheses were tested empirically and rejected before closing the Classical Tier:
1. **Temporal Target Drift Reweighting / Temporal Split:** Monthly Class 0 prevalence stays stationary around `c0 ~ 0.57` across all months with sufficient support (`n >= 2,700`), matching ADR-001 timestamp parity (`PSI = 0.000271`) and adversarial validation (`AUC = 0.499081`). Temporal splitting and time-decay weighting were rejected.
2. **Underscore-Joined Word Corruption Normalization:** Only `0.28%` of rows contain underscore-joined tokens, exhibiting virtually the same error rate as unaffected rows (`7.89%` vs. `7.75%`). Custom de-underscoring regex preprocessing was rejected.
3. **Independent Regime-Specific Probability Multipliers:** Optimizing separate 4-class multipliers independently per `if_2` regime degraded 5-fold nested OOF Macro-F1 from `0.8437` (`0.843659`) to `0.8364` due to threshold overfitting on low-support regimes. Global nested consensus multipliers were retained.
4. **`if_2 == 10` Specialist TF-IDF Model (Fold-0 Gate):** Fitting separate n-gram TF-IDF classifiers exclusively inside `if_2 == 10` reduced Fold-0 Macro-F1 on that slice from `0.6187` (global corpus vocabulary) to `0.6016`. Losing 60% of out-of-regime training vocabulary hurt precision/recall on ambiguous comments; regime-specific text sub-models were rejected.

### 4.4 Classical Lexical Ceiling and Transition to Contextual Transformers
- Replacing the regularized linear Level-2 meta-learner with a non-linear `LogReg + LightGBM` Level-2 blend over the same 6 Level-1 predictions produced only `0.2240` Log-Loss and `0.8439` Macro-F1 (`+0.0002` above `0.843659`), demonstrating that pure n-gram, target-encoded, and GBDT tabular signals saturate near `~0.844` CV.
- Qualitative error inspection shows remaining failures stem from structural semantics invisible to bag-of-n-grams: quoted or reported speech (`"..."`), sarcasm/irony where negative phrasing expresses agreement, violent idioms lacking harmful intent, and target-of-attack attribution (distinguishing Classes 1, 2, and 3). Closing this remaining `~0.05` oracle gap motivates fine-tuned contextual Transformers (**`DeBERTa-v3-base`**, `max_len=256/384`) trained strictly on the locked 5-fold split before final cross-tier late-fusion stacking.

---

## 5. Reproducible Execution

```bash
# Train all 7 independent Level-1 classical configurations
uv run ccp-train-classical --device gpu --models all --folds 0,1,2,3,4

# Fit Level-2 regime-aware stacker and export validated submission CSV
uv run ccp-stack-classical --models sparse_linear,nbsvm,lightgbm,xgboost,catboost,catboost_text --export-submission submissions/classical_stack.csv

# Run sliced error analysis on the stacked OOF predictions
uv run ccp-error-analysis --models sparse_linear,nbsvm,lightgbm,xgboost,catboost,catboost_text,classical_stack --primary classical_stack --output artifacts/classical/error_analysis_stack.json
```
