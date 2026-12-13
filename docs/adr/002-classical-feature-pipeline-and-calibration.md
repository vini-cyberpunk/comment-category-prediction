# ADR-002: Unified Classical Feature Pipeline, Family Independence, and Nested Calibration

- **Status:** Accepted
- **Date:** 2026-12-13
- **Scope:** Stage 2 Feature Engineering, Level-1 Classical Model Families, and Post-Processing
- **Artifacts:**
  - `src/comment_category_prediction/features.py`
  - `src/comment_category_prediction/metrics.py`
  - `src/comment_category_prediction/legacy.py`
  - `src/comment_category_prediction/stage2_models.py`
  - `src/comment_category_prediction/stage2_cli.py`
  - `notebooks/02_classical_ml_progression.ipynb`
  - `artifacts/stage2/` (OOF/test `.npy` arrays and `classical_benchmark_summary.json` generated via `uv run ccp-stage2`)

---

## 1. Context

Stage 1 established a locked 5-fold `StratifiedGroupKFold` contract (`data/processed/train_folds.parquet`) and identified four concrete flaws in the legacy workflow (`notebooks/archive/23f3002456-notebook-t12026.ipynb`):
1. Coarse binning of `if_1` and `if_2` merged distinct behavioral regimes (`if_2 == 9` at 87.90% Class 0 combined with `if_2 == 10` at 6.77% Class 0 / 68.24% Class 2) and discarded `post_id` entirely despite 100% train/test overlap.
2. Destructive regex cleaning stripped punctuation, URLs, digits, casing, single-letter tokens, and English stopwords (removing negations and pronouns such as `not`, `no`, `you`, `they`) before unigram/bigram TF-IDF, leaving models vulnerable to the ~41.7% synthetic perturbation rate (`..`, `,,`, hapax 2-5 char insertions, space-shifted words).
3. Inconsistent feature code between train and validation introduced `sentence_count_log` skew and ad-hoc outlier clipping.
4. `class_weight="balanced"` distorted multiclass probability calibration (inflating log-loss), and sparse 101k-column LightGBM suffered severe training slowdowns.

---

## 2. Architectural Decisions

### 2.1 Unified Stateless + Fold-Safe Feature Pipeline
- **Stateless Row Transform (`extract_base_features`):** Shared identically across train, validation, test, and single-row serving (`src/comment_category_prediction/features.py`).
  - Preserves exact `if_1`, `if_2`, `log1p` transforms, ratios (`if_1 / (if_2 + 1)`), binary regime boundaries (`if2_eq_4`, `if2_5_to_8`, `if2_eq_9`, `if2_eq_10`, `if2_11_to_19`, `if2_20_to_49`, `if2_50_to_499`, `if2_ge_500`), and discrete categorical state pairs (`if_pair_cat`).
  - Explicitly encodes nulls in `race`, `religion`, and `gender` as `"<MISSING>"` (100% aligned with `if_1 == 0`) alongside `identity_tag_count` and `any_identity_tag`.
  - Computes non-destructive stylometrics (fixing `sentence_count_log1p = log1p(sentence_count)`) plus perturbation counts (`double_dot_count`, `double_comma_count`, `vowelless_2_6_count`).
- **Fold-Safe Bayesian OOF Target Encoding (`SmoothedOOFTargetEncoder`):** Fits `m`-smoothed (`m=20.0`) multiclass class priors for `post_id_cat`, `if_pair_cat`, `race`, `religion`, and `gender` strictly inside each outer training fold (`fold != k`), using an inner 4-fold `StratifiedGroupKFold` for the training rows themselves so no row observes its own target.

### 2.2 Dual Text Representations and Linear Conditioning
- **Word + Subword `char_wb` TF-IDF:** Word `(1, 2)` n-grams with `token_pattern=r"(?u)\b\w+\b"` and `stop_words=None` retain critical negations and pronouns, paired with `char_wb (3, 4)` n-grams (`min_df=20`, `max_features=60_000`) to handle character transpositions, space-shifted splits, and random token insertions.
- **Conditioning (`LINEAR_BOUNDED_NUMERIC_COLUMNS`):** Preliminary Fold-0 runs showed that feeding raw unbounded counts (`if_1` up to 1860, `if_2` up to 1833) alongside unit-norm TF-IDF vectors caused `lbfgs` convergence stalls at 300 iterations (`118.5s`, `F1=0.8154`, `log_loss=0.2637`). Restricting the Sparse Linear branch to `log1p`-bounded and ratio features clipped to `[-10, 10]` resolved conditioning (`201` iterations, `F1=0.8189`, `log_loss=0.2660` unweighted on Fold 0; vs. Word-only `F1=0.7970`, `log_loss=0.2870`).

### 2.3 Strict Level-1 Independence Across Three Model Families
To preserve diversity for Stage 4 stacking and Stage 3 Transformer blending, **outer-fold OOF predictions are never passed as features between Level-1 families**:
1. **Sparse Linear (`sparse_linear`):** `LogisticRegression(solver="lbfgs", alpha=0.5)` unweighted on conditioned tabular + OHE + Word `(1,2)` + `char_wb (3,4)` TF-IDF. Also serves as the low-latency CPU serving candidate (`< 30 ms` target via `SparseLinearBundle.predict_proba_raw`).
2. **LightGBM (`lightgbm`):** Tabular + OOF target encodings + native LightGBM training-vocab categoricals + fold-fit `TruncatedSVD(32)` + 8 strictly inner-CV text-only features (`SGDClassifier` + `ComplementNB` fit via 4-fold inner `StratifiedGroupKFold` purely on `fold != k` text), early-stopped on `fold == k` (`eval_X`, `eval_y`). Preliminary Fold-0 benchmark: `F1=0.8377`, `log_loss=0.2349` (vs. legacy Fold-0 `LR F1=0.8080`, `log_loss=0.3148`, and legacy 20k-feature `LGBM F1=0.8038`, `log_loss=0.3009`).
3. **CatBoost (`catboost`):** Native ordered categorical boosting over `post_id_cat`, `race`, `religion`, `gender`, `if1_regime_cat`, `if2_regime_cat`, `if_pair_cat` + unified tabular + OOF encodings + fold-fit `TruncatedSVD(32)` + strictly inner-CV text-only features.
   - **Rejected Alternative (CPU Default):** Preliminary Fold-0 runs showed CatBoost's online `text_features` alone reached only `F1=0.7193`, `log_loss=0.3431` in `348s` (`depth=5`), whereas CatBoost with native `cat_features + SVD(32) + inner_txt` reached `F1=0.8376`, `log_loss=0.2349`. Native `text_features` remains opt-in via `--catboost-native-text` (e.g., for GPU runs) and `allow_writing_files=False` prevents `catboost_info/` creation.

### 2.4 Calibrated Probabilities and Nested OOF Macro-F1 Optimization
- **Unweighted Training + Post-Hoc Multipliers:** All three Stage 2 families optimize proper multiclass log-loss directly without `class_weight="balanced"`, preserving calibrated probability estimates for Stage 4 stacking.
- **Leak-Free Threshold/Multiplier Tuning (`nested_oof_multiplier_tuning`):** Positive class multipliers $w = (1, w_1, w_2, w_3)$ maximizing Macro F1 are fit exclusively on 4 training folds (`folds != k`) via log-space coordinate search + Powell refinement and evaluated on the held-out fold (`folds == k`). Saved `.npy` arrays (`artifacts/stage2/*_{oof,test}.npy`) store raw calibrated probabilities so Stage 4 meta-learning receives undistorted simplex outputs.

---

## 3. Execution and Artifact Contract

All 5-fold Stage 2 evaluations run reproducibly via the resumable CLI:
```bash
uv run ccp-stage2 --device cpu --models all --folds 0,1,2,3,4
```
Full 5-fold metrics, per-class F1 (`0..3`), perturbation-slice comparisons, and CPU serving latency (`p50`, `p95` ms) are recorded in `artifacts/stage2/classical_benchmark_summary.json` and visualized in `notebooks/02_classical_ml_progression.ipynb`.
