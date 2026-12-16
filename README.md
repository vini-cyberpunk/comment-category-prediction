# Comment Category Prediction

End-to-end multimodal NLP and tabular classification system for 4-class moderation classification (`198,000` labeled comments, heavily imbalanced classes evaluated on **Macro F1**). The repository pairs a leak-free **11-model Multimodal Ensemble (`0.8826` 5-fold CV / `0.88477` Public LB / `0.87508` Private LB)** for offline scoring with an exported **`11.69 MB` pure-CPU FastAPI + Streamlit service (`22.38 ms` p50 / `23.86 ms` p95)** featuring automated fairness-aware human-review routing.

*Dataset note:* The underlying dataset originated from the private *Comment Category Prediction Challenge* (IITM Kaggle InClass) and was independently engineered and upgraded afterward.

---

## Headline Results

| Metric / Capability | Baseline (`linear_word`) | Classical L2 (`classical_stack`) | Single DL (`ultrabert_150m_mm`) | Grand Ensemble (`grand_ensemble`) | Net Gain (Baseline -> Grand) |
|---|---:|---:|---:|---:|---:|
| **5-Fold Locked CV Macro F1 (Raw / Tuned)** | `0.7965 / 0.8082` | `0.8426 / 0.8437` | `0.8692 / 0.8691` | **`0.8826 / 0.8827`** | **`+0.0861` raw (`+0.0389` vs L2)** |
| **5-Fold Multiclass Log-Loss** | `0.2853` | `0.2258` | `0.2035` | **`0.1803`** | **`-0.1050`** |
| **Calibration Error (10-Bin ECE)** | -- | `0.0020` | `0.0172` | **`0.0019`** | **`9.2x` better than single DL** |
| **Minority Class 3 F1** | `0.6297` (tuned) | `0.7052` (tuned) | `0.7734` (raw) | **`0.8065`** (raw) | **`+10.13` pts vs `classical_stack`** |
| **Kaggle Public / Private LB Macro F1** | -- | `0.84669 / 0.83589` | `0.87912 / 0.86853` | **`0.88477 / 0.87508`** | **`+0.0392` Private LB vs L2** |
| **Online CPU Inference (`sparse_linear` Tier)** | -- | -- | -- | **`22.38 ms` p50 / `23.86 ms` p95** | **`11.69 MB` pure-CPU bundle** |

---

## Verified End-to-End Model Progression

All cross-validation results are evaluated strictly out-of-fold on the immutable `StratifiedGroupKFold(n_splits=5, random_state=42)` split grouped by `canonical_comment_hash` (SHA-256 `77f9f55d701b764cc296131011df8e89257594a010e3e2dee82cd8c3231758a7`).

| Model | Tier | Raw Macro F1 | Tuned Macro F1 | Log-Loss | Public LB | Private LB |
|---|---|---:|---:|---:|---:|---:|
| `linear_word` | Classical L1 (Word 1-2 TF-IDF) | `0.7965` | `0.8082` | `0.2853` | -- | -- |
| `sparse_linear` | Classical L1 (Word 1-3 + `char_wb` 3-5) **[CPU Tier]** | `0.8193` | `0.8268` | `0.2603` | -- | -- |
| `lightgbm` | Classical L1 (Leaf-Wise GBDT + `gbdt_text_v2`) | `0.8379` | `0.8392` | `0.2311` | `0.83961` | `0.83130` |
| `xgboost` | Classical L1 (Depth-Wise CUDA `hist` + `gbdt_text_v2`) | `0.8381` | `0.8395` | `0.2304` | -- | -- |
| `classical_stack` | Classical L2 (Regime LogReg, 6 L1 Families) | `0.8426` | `0.8437` | `0.2258` | `0.84669` | `0.83589` |
| `ultrabert_150m_mm` | DL Multimodal (`UltraBERT-150M`, `len=256`, `ep=3`) | `0.8692` | `0.8691` | `0.2035` | `0.87912` | `0.86853` |
| `deberta_v3_large_mm` | DL Multimodal (`DeBERTa-v3-large`, `len=384` H+T, `ep=2`) | `0.8756` | `0.8753` | `0.1946` | -- | -- |
| `roberta_large_mm` | DL Multimodal (`RoBERTa-large`, `len=384` H+T, `ep=2`) | `0.8759` | `0.8757` | `0.1969` | -- | -- |
| `ultrabert_380m_mm` | DL Multimodal (`UltraBERT-380M`, `len=384` H+T, `ep=2`) | `0.8760` | `0.8764` | `0.1999` | -- | -- |
| **`grand_ensemble`** | **`0.65 * LogReg(11 L1) + 0.35 * TempBlend(5 Fam.)`** | **`0.8826`** | **`0.8827`** | **`0.1803`** | **`0.88477`** | **`0.87508`** |
| *11-Model Oracle* | *Theoretical upper bound across 11 L1 models* | *0.9416* | *--* | *--* | *--* | *--* |

*Notes: Target classes (`0-3`) are anonymized Kaggle integers empirically characterized in [TECHNICAL_REPORT.md §2.1](docs/TECHNICAL_REPORT.md#21-class-imbalance--forensic-structure) (Class 0: standard/low-risk `57.7%`; Class 1: identity-associated `8.0%`; Class 2: moderated/flagged `31.5%`; Class 3: severe minority `2.8%`). The `11-Model Oracle` (`0.9416`) is a theoretical OOF upper bound assuming perfect per-row model selection (not a submittable model).*

---

## Two-Tier System Architecture

```mermaid
flowchart LR
    RAW["Raw Data + Shared Contract: extract_base_features (features.py)"] --> CV["Locked 5-Fold StratifiedGroupKFold (canonical_comment_hash)"]
    CV --> CL["7 Independent Classical L1 Models (Sparse Linear, NBSVM, LGBM, XGB, CatBoost)"]
    CV --> DL["4 Multimodal Transformers on 2xT4 DDP (UltraBERT-150M + Large Trio)"]
    CL --> GE["Tier 1: Offline Batch Grand Stacker (0.65 LogReg + 0.35 TempBlend) | 0.8826 CV, 0.87508 Private LB, 0.0019 ECE"]
    DL --> GE
    RAW --> EXP["ccp-export-serving-bundle: models/serving_bundle.joblib (11.69 MB)"]
    EXP --> API["Tier 2: Online Pure-CPU FastAPI + Streamlit | 22.38 ms p50, 23.86 ms p95 | Fairness Review Routing (margin < 0.25)"]
```

---

## Key Engineering Highlights

- **Leak-Free Forensic Validation:** Forensic audits ([ADR-001](docs/adr/001-validation-and-leakage-contract.md)) proved `0.4991` adversarial train/test AUC (no covariate shift), `100%` test `post_id` overlap, `100%` structural alignment between `if_1 == 0` and missing demographic columns, sharp `if_2` moderation regime step-changes, `~41.7%` synthetic text noise, and duplicate label conflicts up to `11.04%`. Locking `StratifiedGroupKFold` on `canonical_comment_hash` eliminates cross-fold text leakage while preserving domain priors via strictly in-fold OOF target encoding (`SmoothedOOFTargetEncoder`).
- **Multimodal Text + Tabular Fusion (`2xT4` DDP):** Combines `[META]` structured prefixes, FP32-guarded `PLRNumericalEmbedding`, 2-layer GLU `GatedTabularEncoder`, `WeightedLastKLayerPooling(k=4)`, FP32 `TabularGuidedCrossAttentionPooling`, `FiLM` modulation, and 5-branch Multi-Sample Dropout with LLRD (`0.95`). Error analysis on `UltraBERT-150M` drove `max_len=384` Head+Tail truncation, 2-epoch `eval_per_epoch=4` checkpointing, non-reentrant gradient checkpointing, and unconditional FP32 master-weight casting (`model.float()`) for `DeBERTa-v3-large`.
- **Calibrated Hybrid Meta-Stacking (`9.2x` Lower ECE):** `ccp-stack-multimodal` blends 55-feature regime-aware `LogisticRegression` (`65%`) with analytical-gradient `TempBlend` (`35%`), cutting 10-bin ECE from `0.0172` to `0.0019` (`+0.0001` nested threshold delta -> raw `argmax` safely exported).
- **Identity Subgroup Fairness Audit & Deployed Routing:** Auditing `error_analysis_grand_ensemble.json` surfaced elevated Class-1 false-positive rates on demographic-mention slices (`white` `26.9%`, `black` `26.1%`, `muslim` `25.0%`, `jewish` `19.8%`, `transgender` `16.3%` vs. `race=none` `3.4%`, `religion=none` `3.7%`, `gender=none` `5.1%`) alongside `39.8%` FNR on untagged (`<MISSING>`) Class-1 comments. Online inference ([serving.py](src/comment_category_prediction/serving.py)) actively mitigates false-positive escalation by flagging borderline identity-tagged Class 1 / Class 2 predictions (`top1_top2_margin < 0.25`) for human moderation (`review_recommended: true`).
- **Zero Train/Serving Skew:** Both offline classical models and `models/serving_bundle.joblib` (`220,213` features, `296.61s` full-train CPU export, `22.38 ms` p50 / `23.86 ms` p95 single-row CPU latency) share `extract_base_features` verbatim.

---

## Repository Map

| Component | Path | Purpose |
|---|---|---|
| Technical Report | [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) | End-to-end architecture, forensic findings, benchmarks, fairness audit, and serving |
| Architecture Decisions | [ADR-001](docs/adr/001-validation-and-leakage-contract.md), [ADR-002](docs/adr/002-classical-feature-pipeline-and-calibration.md), [ADR-003](docs/adr/003-multimodal-deep-learning-and-stacking.md) | Locked CV contract, classical pipeline, multimodal DL + grand stacker specs |
| Executed Notebooks | [01 EDA & Forensics](notebooks/01_data_forensics_and_eda.ipynb), [02 Classical ML](notebooks/02_classical_ml_progression.ipynb), [03 Deep Learning](notebooks/03_deep_learning_transformer.ipynb), [04 Stacking & Fairness](notebooks/04_stacking_error_and_fairness_audit.ipynb) | Thin visualization & reporting layers over verified JSON artifacts |
| Archived Notebook | [notebooks/archive/23f3002456-notebook-t12026.ipynb](notebooks/archive/23f3002456-notebook-t12026.ipynb) | Original pre-refactor single-split notebook preserved for historical reference |
| Core ML Package | [src/comment_category_prediction/](src/comment_category_prediction) | Schema, CV, features, compat, forensics, classical models, DL DDP trainer, stacker, error/fairness analysis, serving |
| Online API & UI | [app/api.py](app/api.py), [app/streamlit_app.py](app/streamlit_app.py) | FastAPI microservice (`/health`, `/predict`, `/predict/batch`) and Streamlit moderation workbench |
| Containerization & CI | [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [ci.yml](.github/workflows/ci.yml) | Reproducible multi-service deployment and CPU-only GitHub Actions CI |
| Test Suite | [tests/](tests) | Fast offline unit and contract tests (CV isolation, feature parity, DL mock DDP, stacking, fairness, API) |

---

## Quickstart

### 1. Environment Setup (CPU + Serving)
```bash
uv sync --locked --group dev --extra serving
# Optional GPU/DL training extras:
# uv sync --locked --group dev --extra serving --extra dl
```

### 2. Export Pure-CPU Bundle & Run Local Services
```bash
# Place Kaggle comment-category-prediction-challenge CSVs in data/raw/, then export serving bundle:
# Train SparseLinearBundle on data/raw/train.csv -> models/serving_bundle.joblib
uv run ccp-export-serving-bundle

# Start FastAPI microservice (http://127.0.0.1:8000/docs)
uv run uvicorn app.api:app --host 0.0.0.0 --port 8000

# Start Streamlit moderation workbench (http://127.0.0.1:8501)
uv run streamlit run app/streamlit_app.py
```

### 3. Docker Compose
```bash
docker compose up --build
```
Mounts `./models:/app/models:ro` into both `api` (`:8000`) and `ui` (`:8501`).

### 4. Verification & QA Checks
```bash
uv run ruff check .
uv run mypy src/
uv run pytest -q
```
