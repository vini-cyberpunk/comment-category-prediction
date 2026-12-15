"""Fast offline unit tests for pure-CPU ServingBundle, fairness routing, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from app.api import create_app
from fastapi.testclient import TestClient

from comment_category_prediction.config import (
    CVConfig,
    ForensicsPaths,
    ServingPaths,
)
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.serving import (
    CommentCategoryPredictor,
    ServingBundle,
    evaluate_fairness_review,
    payloads_to_dataframe,
    train_and_export_serving_bundle,
)


def _make_synthetic_serving_repo(tmp_path: Path, n_rows: int = 80) -> pd.DataFrame:
    comments = []
    labels = []
    for i in range(n_rows):
        cls = i % 4
        labels.append(cls)
        if cls == 0:
            comments.append(f"Constructive policy discussion point {i} about local transit funding.")
        elif cls == 1:
            comments.append(f"Hostile stereotype attack against identity group member {i}!")
        elif cls == 2:
            comments.append(f"What an obnoxious pathetic clown take number {i}!!")
        else:
            comments.append(f"Violent threat and severe abuse statement number {i}!!")

    df = pd.DataFrame(
        {
            "created_date": [f"2024-03-{(i % 25) + 1:02d} 12:00:00+00:00" for i in range(n_rows)],
            "post_id": [72 if i % 2 == 0 else 39 for i in range(n_rows)],
            "emoticon_1": [i % 2 for i in range(n_rows)],
            "emoticon_2": [0] * n_rows,
            "emoticon_3": [0] * n_rows,
            "upvote": [i % 5 for i in range(n_rows)],
            "downvote": [i % 3 for i in range(n_rows)],
            "if_1": [0 if (i % 4 != 1 and i % 3 == 0) else 6 for i in range(n_rows)],
            "if_2": [4 if i % 4 == 0 else 10 for i in range(n_rows)],
            "race": [
                np.nan
                if (i % 4 != 1 and i % 3 == 0)
                else ("black" if i % 4 == 1 else "none")
                for i in range(n_rows)
            ],
            "religion": [
                np.nan
                if (i % 4 != 1 and i % 3 == 0)
                else ("muslim" if i % 8 == 1 else "none")
                for i in range(n_rows)
            ],
            "gender": [
                np.nan if (i % 4 != 1 and i % 3 == 0) else "none" for i in range(n_rows)
            ],
            "disability": [i % 10 == 1 for i in range(n_rows)],
            "comment": comments,
            "label": labels,
        }
    )

    f_paths = ForensicsPaths.from_root(tmp_path)
    f_paths.raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(f_paths.train_path, index=False)
    df.drop(columns=["label"]).iloc[:4].to_csv(f_paths.test_path, index=False)
    pd.DataFrame({"ID": [1, 2, 3, 4], "label": [0, 0, 0, 0]}).to_csv(
        f_paths.sample_path, index=False
    )

    cfg = CVConfig(n_splits=5, random_state=42)
    folds_df, verification = build_cv_splits(df, cfg)
    save_cv_artifacts(folds_df, verification, f_paths, cfg)
    return df


def test_train_export_load_and_predict_single_and_batch(tmp_path: Path) -> None:
    _make_synthetic_serving_repo(tmp_path, n_rows=80)
    bundle, report = train_and_export_serving_bundle(
        tmp_path,
        word_max_features=200,
        char_max_features=200,
        min_df_word=1,
        min_df_char=1,
        seed=42,
    )

    s_paths = ServingPaths.from_root(tmp_path)
    assert s_paths.bundle_path.exists()
    assert report["n_train_rows"] == 80
    assert bundle.cv_manifest_sha256 != ""
    assert bundle.feature_schema_version == "2.0"

    reloaded = ServingBundle.load(s_paths.bundle_path)
    predictor = CommentCategoryPredictor(reloaded)

    payload_1 = {
        "comment": "Thoughtful discussion about municipal infrastructure investment.",
        "post_id": 72,
        "if_1": 0,
        "if_2": 4,
        "upvote": 3,
        "downvote": 0,
    }
    payload_2 = {
        "comment": "Hostile stereotype comment targeting black residents!",
        "post_id": 39,
        "if_1": 6,
        "if_2": 10,
        "race": "black",
        "religion": "none",
        "gender": "none",
        "disability": False,
    }

    one_out = predictor.predict_one(payload_1)
    assert one_out["predicted_class"] in {0, 1, 2, 3}
    assert one_out["latency_ms"] >= 0.0
    assert 0.0 <= one_out["top1_top2_margin"] <= 1.0
    assert abs(sum(one_out["probabilities"].values()) - 1.0) < 1e-4

    # Verify exact feature parity with extract_base_features -> model_bundle
    base_direct = extract_base_features(payloads_to_dataframe([payload_1]))
    direct_probs = reloaded.model_bundle.predict_proba_from_base(base_direct)[0]
    for lbl in range(4):
        assert one_out["probabilities"][str(lbl)] == pytest.approx(float(direct_probs[lbl]), abs=1e-5)

    batch_out = predictor.predict_batch([payload_1, payload_2])
    assert batch_out["n_items"] == 2
    assert len(batch_out["predictions"]) == 2
    assert batch_out["predictions"][0]["predicted_class"] == one_out["predicted_class"]
    assert batch_out["predictions"][0]["probabilities"] == one_out["probabilities"]


class _StubModelBundle:
    """Deterministic stub matching SparseLinearBundle.predict_proba_from_base interface."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs

    def predict_proba_from_base(self, base_df: pd.DataFrame) -> np.ndarray:
        assert len(base_df) == len(self._probs)
        return self._probs


def test_fairness_review_routing_on_borderline_identity_comments() -> None:
    flag_12, reason_12 = evaluate_fairness_review(
        predicted_class=1,
        second_class=2,
        margin=0.08,
        has_identity_tag=True,
    )
    assert flag_12 is True
    assert "Borderline Class 1 vs Class 2" in reason_12

    flag_no_id, _ = evaluate_fairness_review(
        predicted_class=1,
        second_class=2,
        margin=0.08,
        has_identity_tag=False,
    )
    assert flag_no_id is False

    flag_confident, _ = evaluate_fairness_review(
        predicted_class=1,
        second_class=2,
        margin=0.45,
        has_identity_tag=True,
    )
    assert flag_confident is False

    flag_03, _ = evaluate_fairness_review(
        predicted_class=0,
        second_class=3,
        margin=0.05,
        has_identity_tag=True,
    )
    assert flag_03 is False

    # End-to-end CommentCategoryPredictor batch check with controlled probabilities
    stub_probs = np.array(
        [
            [0.03, 0.51, 0.44, 0.02],  # identity-tagged borderline C1 vs C2 -> flag
            [0.03, 0.51, 0.44, 0.02],  # non-identity borderline C1 vs C2 -> do not flag
            [0.02, 0.85, 0.11, 0.02],  # identity-tagged confident C1 (margin=0.74) -> do not flag
        ],
        dtype=np.float64,
    )
    stub_bundle = ServingBundle(
        model_bundle=_StubModelBundle(stub_probs),  # type: ignore[arg-type]
        consensus_multipliers=np.ones(4, dtype=np.float64),
    )
    predictor = CommentCategoryPredictor(stub_bundle)
    payloads: list[dict[str, Any]] = [
        {"comment": "mentioning muslim group policy", "if_1": 6, "if_2": 10, "religion": "muslim"},
        {"comment": "no identity tag borderline", "if_1": 0, "if_2": 10},
        {"comment": "clear explicit attack on black user", "if_1": 8, "if_2": 10, "race": "black"},
    ]
    batch = predictor.predict_batch(payloads)
    assert batch["flagged_for_review_count"] == 1
    assert batch["predictions"][0]["review_recommended"] is True
    assert batch["predictions"][0]["has_identity_tag"] is True
    assert batch["predictions"][1]["review_recommended"] is False
    assert batch["predictions"][1]["has_identity_tag"] is False
    assert batch["predictions"][2]["review_recommended"] is False


def test_fastapi_missing_bundle_and_inference_endpoints(tmp_path: Path) -> None:
    _make_synthetic_serving_repo(tmp_path, n_rows=80)
    bundle_file = ServingPaths.from_root(tmp_path).bundle_path

    # 1. Missing bundle returns degraded health (200) and actionable 503 on inference
    api_app = create_app(bundle_path=bundle_file)
    client = TestClient(api_app)

    health_missing = client.get("/health")
    assert health_missing.status_code == 200
    h_json = health_missing.json()
    assert h_json["status"] == "degraded"
    assert h_json["bundle_loaded"] is False
    assert "ccp-export-serving-bundle" in h_json["message"]
    assert h_json["verified_progression"]["serving_tiers"]["batch_tier"]["cv_macro_f1"] == 0.882627

    pred_missing = client.post("/predict", json={"comment": "test comment"})
    assert pred_missing.status_code == 503
    assert "ccp-export-serving-bundle" in pred_missing.json()["detail"]

    batch_missing = client.post("/predict/batch", json={"items": [{"comment": "test comment"}]})
    assert batch_missing.status_code == 503

    # 2. Export bundle and verify live lazy loading on /health, /predict, and /predict/batch
    train_and_export_serving_bundle(
        tmp_path,
        output_path=bundle_file,
        word_max_features=200,
        char_max_features=200,
        min_df_word=1,
        min_df_char=1,
        seed=42,
    )

    health_ok = client.get("/health")
    assert health_ok.status_code == 200
    assert health_ok.json()["status"] == "ok"
    assert health_ok.json()["bundle_loaded"] is True
    assert health_ok.json()["model_version"] == "0.1.0"

    pred_ok = client.post(
        "/predict",
        json={
            "comment": "Thoughtful discussion about municipal transit funding.",
            "post_id": 72,
            "if_1": 0,
            "if_2": 4,
            "upvote": 2,
        },
    )
    assert pred_ok.status_code == 200
    p_json = pred_ok.json()
    assert p_json["predicted_class"] in {0, 1, 2, 3}
    assert abs(sum(p_json["probabilities"].values()) - 1.0) < 1e-4

    # Strict schema validation rejects extra unknown fields
    bad_req = client.post("/predict", json={"comment": "hello", "unexpected_field": 123})
    assert bad_req.status_code == 422

    batch_ok = client.post(
        "/predict/batch",
        json={
            "items": [
                {"comment": "Clean comment one.", "if_1": 0, "if_2": 4},
                {"comment": "Black community policy debate!", "if_1": 6, "if_2": 10, "race": "black"},
                {"comment": "Pathetic liar and clown!!", "if_1": 0, "if_2": 10},
            ]
        },
    )
    assert batch_ok.status_code == 200
    b_json = batch_ok.json()
    assert b_json["n_items"] == 3
    assert len(b_json["predictions"]) == 3
    assert b_json["total_latency_ms"] >= 0.0
    assert 0 <= b_json["flagged_for_review_count"] <= 3
