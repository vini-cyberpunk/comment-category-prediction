# ADR-002: Unified Classical Feature Pipeline, Family Independence, and Nested Calibration

- **Status:** Accepted
- **Date:** 2026-12-13
- **Scope:** Feature Engineering, Independent Level-1 Classical Models, and Nested Post-Processing
- **Artifacts:**
  - `src/comment_category_prediction/features.py`
  - `src/comment_category_prediction/metrics.py`
  - `src/comment_category_prediction/compat.py`
  - `src/comment_category_prediction/legacy.py`
  - `src/comment_category_prediction/classical_models.py`
  - `src/comment_category_prediction/classical_cli.py`
  - `notebooks/02_classical_ml_progression.ipynb`
  - `artifacts/stage2/classical_benchmark_summary.json` (plus `{linear_word,sparse_linear,lightgbm,catboost}_{oof,test}.npy`)

---

## 1. Context

The validation contract (ADR-001) established a locked 5-fold `StratifiedGroupKFold` split (`data/processed/train_folds.parquet`, SHA-256 `77f9f55d701b764cc296131011df8e89257594a010e3e2dee82cd8c3231758a7`) and identified four flaws in the archived workflow (`notebooks/archive/23f3002456-notebook-t12026.ipynb`):
1. Coarse binning of `if_1` and `if_2` collapsed distinct regimes (`if_2 == 9` at 87.90% Class 0 merged with `if_2 == 10` at 6.77% Class 0 / 68.24% Class 2) and omitted `post_id` despite 100% train/test overlap.
2. Destructive text cleaning stripped punctuation, URLs, digits, casing, single-letter tokens, and English stopwords (removing negations and pronouns such as `not`, `no`, `you`, `they`) before word-only TF-IDF, leaving the model exposed to the ~41.7% synthetic perturbation rate.
3. Unsynchronized train/validation preprocessing introduced `sentence_count_log` skew and ad-hoc winsorization.
4. `class_weight="balanced"` distorted multiclass probability calibration, and wide sparse 101k-column LightGBM trees incurred severe CPU runtime cost.

---

## 2. Architectural Decisions

### 2.1 Unified Stateless + Fold-Safe Feature Pipeline
- **Stateless Row Transform (`extract_base_features`):** Shared identically across training, validation, test, and single-row serving (`src/comment_category_prediction/features.py`).
  - Retains exact `if_1`, `if_2`, `log1p` transforms, ratios (`if_1 / (if_2 + 1)`), fine-grained regime indicators (`if2_eq_4`, `if2_5_to_8`, `if2_eq_9`, `if2_eq_10`, `if2_11_to_19`, `if2_20_to_49`, `if2_50_to_499`, `if2_ge_500`), and joint discrete state categories (`if_pair_cat`).
  - Explicitly represents nulls in `race`, `religion`, and `gender` as `"<MISSING>"` (100% aligned with `if_1 == 0`) alongside `identity_tag_count` and `any_identity_tag`.
  - Computes non-destructive stylometrics (fixing `sentence_count_log1p = log1p(sentence_count)`) and perturbation counters (`double_dot_count`, `double_comma_count`, `vowelless_2_6_count`).
- **Fold-Safe Bayesian OOF Target Encoding (`SmoothedOOFTargetEncoder`):** Fits `m`-smoothed (`m=20.0`) multiclass class priors for `post_id_cat`, `if_pair_cat`, `race`, `religion`, and `gender` strictly inside each outer training fold (`fold != k`), using an inner 4-fold `StratifiedGroupKFold` for the training rows themselves so no row observes its own target.

### 2.2 Dual Text Representations and Linear Conditioning
- **Word + Subword `char_wb` TF-IDF:** Word `(1, 2)` n-grams (`token_pattern=r"(?u)\b\w+\b"`, `stop_words=None`, `max_features=80_000`) retain negations and pronouns, paired with `char_wb (3, 4)` n-grams (`min_df=20`, `max_features=60_000`) to capture character transpositions, space-shifted splits, and random token insertions.
- **Conditioning (`LINEAR_BOUNDED_NUMERIC_COLUMNS`):** For `lbfgs` optimization alongside unit-norm TF-IDF vectors, the Sparse Linear branch uses `log1p`-bounded and ratio features standardized and clipped to `[-10, 10]`, avoiding extreme scale imbalance from raw counts (`if_1` up to 1860, `if_2` up to 1833).

### 2.3 Strict Level-1 Independence Across Three Model Families
To preserve model diversity for downstream stacking and Transformer blending, **outer-fold OOF predictions are never passed as features between Level-1 families**:
1. **Sparse Linear (`sparse_linear`):** Unweighted `LogisticRegression(solver="lbfgs", alpha=0.5)` via `compat.make_logistic_regression` over conditioned tabular + OHE + Word `(1, 2)` + `char_wb (3, 4)` TF-IDF. `SparseLinearBundle` also provides a unified low-latency CPU serving path.
2. **LightGBM (`lightgbm`):** Tabular + OOF target encodings + training-vocab categoricals + fold-fit `TruncatedSVD(32)` + 8 strictly inner-CV text-only probabilities (`SGDClassifier` + `ComplementNB` fit via 4-fold inner `StratifiedGroupKFold` purely on `fold != k` text), early-stopped via `compat.fit_lgbm_early_stopping`.
3. **CatBoost (`catboost`):** Native ordered categorical boosting over `post_id_cat`, `race`, `religion`, `gender`, `if1_regime_cat`, `if2_regime_cat`, `if_pair_cat` + tabular + OOF encodings + fold-fit `TruncatedSVD(32)` + strictly inner-CV text-only probabilities (`allow_writing_files=False`).
   - **Rejected Alternative (CPU Default):** CatBoost's online string `text_features` imposes substantial CPU runtime overhead while underperforming dense SVD + inner-CV text features; native `text_features` remains opt-in via `--catboost-native-text`.

### 2.4 Calibrated Probabilities and Nested OOF Macro-F1 Optimization
- All classical Level-1 families optimize proper multiclass log-loss directly without `class_weight="balanced"`, preserving calibrated probability simplex outputs in `artifacts/stage2/*_{oof,test}.npy`.
- Positive class multipliers $w = (1, w_1, w_2, w_3)$ for Macro F1 are evaluated strictly via nested outer CV (`nested_oof_multiplier_tuning`), fitting multipliers on 4 training folds (`folds != k`) and scoring on the held-out fold (`folds == k`).

---

## 3. Verified 5-Fold OOF Results

All figures below come directly from `artifacts/stage2/classical_benchmark_summary.json` (198,000 OOF rows across the locked 5-fold split):

| Model | Raw Macro F1 | Nested Macro F1 | Delta F1 | Log-Loss | Nested Acc | Class 0 F1 | Class 1 F1 | Class 2 F1 | Class 3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_word` | 0.796536 | 0.808236 | +0.011700 | 0.285253 | 0.906439 | 0.958249 | 0.772835 | 0.872124 | 0.629735 |
| `sparse_linear` | 0.813897 | 0.820939 | +0.007042 | 0.266344 | 0.912247 | 0.960007 | 0.785153 | 0.882151 | 0.656443 |
| `catboost` | 0.835002 | 0.836618 | +0.001616 | 0.234727 | 0.918328 | 0.961556 | 0.800024 | 0.892328 | 0.692561 |
| `lightgbm` | 0.836826 | 0.838020 | +0.001194 | 0.234610 | 0.918596 | 0.961741 | 0.802793 | 0.892563 | 0.694981 |

### Perturbation Slice Parity (Nested-Tuned Macro F1) and CPU Latency
- **Clean (`125,959` rows) vs. Perturbed (`72,041` rows):**
  - `linear_word`: `0.807306` clean (`log_loss=0.288395`) vs. `0.809896` perturbed (`log_loss=0.279759`)
  - `sparse_linear`: `0.819075` clean (`log_loss=0.270787`) vs. `0.824349` perturbed (`log_loss=0.258575`)
  - `catboost`: `0.835116` clean (`log_loss=0.238083`) vs. `0.839330` perturbed (`log_loss=0.228859`)
  - `lightgbm`: `0.836172` clean (`log_loss=0.238066`) vs. `0.841379` perturbed (`log_loss=0.228567`)
- **Single-Comment CPU Latency (`sparse_linear`, 200 trials):** `p50 = 21.609 ms`, `p95 = 22.648 ms`, `mean = 21.614 ms`, `max = 24.165 ms` (under the 30 ms target).
- **Key Verified Deltas:**
  - Adding `char_wb (3,4)` subwords (`sparse_linear` vs. `linear_word`) improved raw Macro F1 by `+0.017361`, nested Macro F1 by `+0.012703`, Class 3 F1 by `+0.026708`, and reduced Log-Loss by `0.018909`.
  - Tree interactions over unified `if_1`/`if_2` regimes, OOF `post_id` encodings, SVD, and inner-CV text features (`lightgbm` vs. `sparse_linear`) added `+0.017081` nested Macro F1, `+0.038538` Class 3 F1, and reduced Log-Loss by `0.031734`.
  - **Legacy Reference Note:** Full 5-fold legacy reproduction (`--models legacy`) is deferred/optional because sparse 101k-feature LightGBM trees impose heavy CPU cost; the archived single-split notebook (`notebooks/archive/23f3002456-notebook-t12026.ipynb`) reported `0.8240` Macro F1 for its LR/LightGBM voting blend (Class 3 F1 `0.66`), which both `lightgbm` (`0.838020`) and `catboost` (`0.836618`) surpass on the duplicate-grouped 5-fold split.

---

## 4. Reproducible Execution

```bash
uv run ccp-train-classical --device cpu --models linear_word,linear,lgbm,catboost --folds 0,1,2,3,4
```
Optional legacy reproduction remains available via `--models legacy --legacy-max-features 20000` (or full features with `--models legacy`).
