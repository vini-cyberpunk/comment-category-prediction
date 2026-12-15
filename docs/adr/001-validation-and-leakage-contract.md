# ADR-001: Validation Strategy and Leakage Contract

- **Status:** Accepted
- **Date:** 2026-12-13
- **Scope:** Data Forensics, Cross-Validation Contract, and Downstream Modeling Rules
- **Artifacts:**
  - `artifacts/forensics/forensics_summary.json`
  - `data/processed/train_folds.parquet`
  - `configs/cv_manifest.json`
  - `notebooks/01_data_forensics_and_eda.ipynb`

---

## 1. Context

The archived baseline workflow (`notebooks/archive/23f3002456-notebook-t12026.ipynb`) evaluated models on a single 80/20 random `train_test_split`, dropped `post_id` and `created_date`, collapsed `if_1` and `if_2` into coarse manual bins, and relied on unverified assumptions about missingness and duplicate comments. Before introducing classical tabular/linear baselines, Deep Learning Transformers, or ensembling and calibration, we require a verified forensic audit of `data/raw/` (`train.csv`, `test.csv`, `Sample.csv`) and an immutable 5-fold cross-validation contract.

---

## 2. Forensic Evidence

All statistics below were measured directly by `comment_category_prediction.cli` on `data/raw/`:

### 2.1 Dataset Schema and Class Imbalance
- `train.csv`: 198,000 rows x 15 columns; `test.csv`: 102,000 rows x 14 columns; `Sample.csv`: 102,000 rows (`ID` 1..102000).
- Target distribution (`label`) is heavily imbalanced across four classes:
  - Class 0: 114,173 (57.6631%)
  - Class 1: 15,918 (8.0394%)
  - Class 2: 62,440 (31.5354%)
  - Class 3: 5,469 (2.7621%)
- Primary evaluation metric is **Macro F1**, where minority Classes 1 and 3 carry 50% of total metric weight despite representing only 10.80% of training rows.
- `train.comment` contains 1 null/empty row (`if_1=4`, `if_2=4`, `label=0`); `test.comment` has 0 nulls or empty strings.

### 2.2 Structural Missingness
- `race`, `religion`, and `gender` have identical missing counts within each split: 145,423 rows in `train` (73.4460%) and 75,269 rows in `test` (73.7931%).
- Missingness aligns **100.00%** with `if_1 == 0`: every row with `if_1 == 0` has null `race`, `religion`, and `gender`, and every row with `if_1 > 0` (52,577 train; 26,731 test) has 0 nulls across those three columns.
- `disability` has 0 nulls in both splits (1.3854% `True` in train; 1.3294% `True` in test).
- Implication: nulls in `race`, `religion`, and `gender` encode an explicit structural state (`if_1 == 0`, meaning identity-group attributes were not evaluated/present), not random data corruption.

### 2.3 Train-vs-Test Distribution Parity
- **Numeric parity:** All 8 numeric columns (`post_id`, `emoticon_1`, `emoticon_2`, `emoticon_3`, `upvote`, `downvote`, `if_1`, `if_2`) exhibit near-zero drift between `train` and `test`: maximum KS statistic is 0.003472 (`if_1`, `p = 0.3908`), and all PSI values are <= 0.000076.
- **Categorical parity:** `race`, `religion`, `gender`, and `disability` (with explicit `<MISSING>` level) have PSI <= 0.000174 and Total Variation Distance (TVD) <= 0.003775.
- **Temporal parity (`created_date`):** Both splits span the identical 27-month range from `2022-04-29` through `2024-06-11`, unsorted by timestamp, with monthly volume PSI = 0.000271, TVD = 0.005738, and max monthly share difference = 0.1460 percentage points. The train/test partition is a random/stratified split across time, **not** a temporal holdout.
- **Site/thread parity (`post_id`):** `train` contains 52 unique `post_id` values and `test` contains 45 unique `post_id` values. All 45 `test` values appear in `train` (**100.00%** of `test` rows match a training `post_id`), with share PSI = 0.001324 and TVD = 0.004485. Just two values (`post_id=72` at 35.12% and `post_id=39` at 20.68%) account for 55.80% of training rows.

### 2.4 Duplicate Comments and Label Noise Floor
- **Exact text duplicates:** 260 rows across 103 multi-row groups in `train` (157 extra rows); 142 `test` rows (0.1392%) appear verbatim in `train`. In `train`, 5 of 103 multi-row groups (4.8544%) disagree on `label`.
- **Normalized text duplicates** (lowercased, punctuation/whitespace stripped): 692 rows across 239 multi-row groups in `train` (453 extra rows); 360 `test` rows (0.3529%) match `train`. Label conflict rate rises to 20 of 239 multi-row groups (8.3682%; 74 rows, 22 minority-label disagreements = 3.1792% disagreement rate inside multi-row groups).
- **Noise-stripped near-duplicates** (removing single-occurrence 2-5 character noise tokens when >= 4 tokens and >= 20 characters remain): 898 rows across 326 multi-row groups in `train` (572 extra rows); 464 `test` rows (0.4549%) match `train`, with 36 conflicting groups (11.0429%; 39 minority-label disagreements = 4.3430% inside multi-row groups).
- Even identical comments with identical `post_id` can carry distinct `if_1`/`if_2` counts and conflicting labels (0 vs 2), establishing an observable label noise floor among repeated texts.

### 2.5 Internal Feature Regimes (`if_1`, `if_2`) and `post_id` Signal
- `if_1` and `if_2` display sharp discrete step-changes rather than smooth continuous trends:
  - `if_2 == 4` (46.33% of train): 97.92% Class 0, 1.93% Class 2, 0.07% Class 1, 0.08% Class 3.
  - `5 <= if_2 <= 8` (10.68%): 87.18% Class 0, 11.67% Class 2.
  - `if_2 == 9` (0.08%): 87.90% Class 0, 10.83% Class 2.
  - `if_2 == 10` (40.75%): 6.77% Class 0, 18.76% Class 1, 68.24% Class 2, 6.23% Class 3.
  - `20 <= if_2 <= 49` (0.13%): 46.54% Class 0, 52.69% Class 2.
  - `50 <= if_2 <= 499` (1.85%): 4.08% Class 0, 13.81% Class 1, 75.22% Class 2, 6.89% Class 3.
  - `if_2 >= 500` (0.007%): 100.00% Class 0.
- The archived coarse binning (`if2_binned`: `<=8`, `9..500`, `>500`) merged `if_2 == 4` with `5..8`, and merged `if_2 == 9` (87.9% Class 0) with `if_2 == 10` (6.8% Class 0), sacrificing 0.014099 nats of mutual information on `if_2` alone (`0.492401` raw vs `0.478302` binned) and 0.015034 nats on the `(if_1, if_2)` joint state (`0.544111` raw vs `0.529077` binned).
- `post_id` carries real predictive signal (`MI = 0.007609` nats, Cramér's V = 0.07022, `p = 0.0`): for example, `post_id=71` has 13.40% Class 1 and 22.89% Class 2, whereas `post_id=123` has 8.50% Class 1 and 41.90% Class 2.

### 2.6 Text Lengths and Synthetic Perturbations
- Comment lengths match tightly across `train` and `test`:
  - Characters (`train`): `p50=211`, `p90=746`, `p95=952`, `p99=998`, `max=1892` (`test p95=949`, `KS=0.003007`, `PSI=0.000213`).
  - Words (`train`): `p50=37`, `p90=128`, `p95=159`, `p99=179`, `max=315` (`test p95=159`, `KS=0.003240`, `PSI=0.000173`).
  - Subword-proxy tokens (`train`): `p50=59`, `p90=202`, `p95=253`, `p99=276`, `max=685` (`test p95=253`, `KS=0.002873`, `PSI=0.000224`).
  - Transformer `max_len=256` covers 95.57% of `train` and 95.70% of `test`; `max_len=384` covers 99.9965% of `train` and 99.9912% of `test`.
- Both splits contain identical synthetic text perturbations (~41.70% of `train` rows vs ~41.88% of `test` rows): double periods `..` (14.70% vs 14.68%), single-occurrence 2-5 character random lowercase tokens (22.65% vs 22.64%), rare vowelless 2-6 character tokens (9.65% vs 9.71%), space-shifted adjacent word boundary errors (2.64% vs 2.66%), and double commas `,,` (0.64% vs 0.64%).
- **Minority Classes:** Class 1 (8.04%) strongly concentrates in identity-annotated comments (`if_1 > 0` in 82.98%, explicit non-`none` identity or disability tag in 78.97%). Class 3 (2.76%) is characterized by shorter median length (24.0 words vs 35-42 in Classes 0-2), `if_2 >= 10` (96.82%), and aggressive/violent rhetoric without elevated identity tags (11.50%).

---

## 3. Decision: Locked 5-Fold Cross-Validation Contract

We lock **5-fold `StratifiedGroupKFold`** (`random_state=42`, `stratify_target=label`, `group_key=canonical_comment_hash`) persisted at `data/processed/train_folds.parquet` and governed by `configs/cv_manifest.json`.

### Rationale
1. **Group by `canonical_comment_hash`:** Grouping prevents exact, normalized, and noise-stripped near-duplicate comments (e.g., identical paragraphs carrying different injected 2-5 char noise tokens) from appearing in both training and validation folds. Because canonical groups are constructed strictly in hierarchy (`exact -> normalized -> denoised long comments`), cross-fold leakage is **0** across all three duplicate tiers.
2. **Do NOT group by `post_id`:**
   - Top-2 `post_id` values (`72` and `39`) represent 55.80% of all rows, making 5 balanced folds impossible under `post_id` grouping.
   - 100.00% of `test` rows belong to `post_id` values present in `train` with matching traffic shares (`PSI=0.001324`). A site-holdout CV would misrepresent the actual evaluation distribution and discard valid site-level prior signal.
3. **Do NOT use a temporal split:** `train` and `test` share identical monthly distributions across 2022-04 to 2024-06 (`PSI=0.000271`), confirming a non-temporal train/test split.
4. **Verification results on locked folds:**
   - All 5 folds contain exactly 39,600 rows (198,000 total).
   - Per-fold class counts match global priors within 0.0731% relative deviation (114,173 -> 22,834-22,835 for Class 0; 15,918 -> 3,183-3,184 for Class 1; 62,440 -> 12,488 for Class 2; 5,469 -> 1,093-1,094 for Class 3).
   - Cross-fold leakage is 0 for exact, normalized, and canonical hashes.

---

## 4. Downstream Leakage and Modeling Rules

1. **Immutable CV Contract:** All Classical ML, Deep Learning, and Ensembling experiments must evaluate OOF **Macro F1** against `data/processed/train_folds.parquet` and verify the SHA-256 checksum in `configs/cv_manifest.json`.
2. **Strict In-Fold Fitting:** TF-IDF/SVD vectorizers, scalers, encoders, frequency tables, SMOTE/resampling (if tested), threshold optimizers, and stacking/blending weights must be fit strictly on each fold's training indices (`fold != k`) and applied to `fold == k`. Never compute corpus-wide statistics across `train + test` or full `train`.
3. **Out-of-Fold `post_id` Encoding:** `post_id` must be retained as a feature, with any target encoding or smoothed Bayesian class-prior encoding computed strictly out-of-fold inside each CV training split.
4. **Preserve Discrete `if_1`/`if_2` and Structural Missingness:** Retain raw `if_1`, `if_2`, `(if_1, if_2)` joint indicators / regime indicators (separating `if_2 == 4`, `5..8`, `9`, `10`, `11..49`, `50..499`, `>=500`), and explicit `<MISSING>` levels (aligned with `if_1 == 0`) rather than coarse manual binning.
5. **Perturbation-Aware Text Modeling:** Because ~41.7% of comments across both `train` and `test` contain synthetic typos/random token insertions, downstream text models should combine word-level features with character n-grams (Classical Tier) and raw cased/punctuated subword inputs (Deep Learning Tier, `max_len=256` minimum, `384` if memory/compute allows) without aggressive spell-stripping that drops signal.
