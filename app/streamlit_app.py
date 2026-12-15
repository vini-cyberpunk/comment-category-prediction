"""Streamlit interactive moderation and benchmark verification workbench."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from comment_category_prediction.config import DEFAULT_SERVING_BUNDLE_REL_PATH
from comment_category_prediction.serving import (
    VERIFIED_PROGRESSION_SUMMARY,
    CommentCategoryPredictor,
)

_PRESETS: dict[str, dict[str, Any]] = {
    "Custom Input": {
        "comment": "I appreciate the thoughtful breakdown of municipal transit funding in this report.",
        "post_id": 72,
        "if_1": 0,
        "if_2": 4,
        "upvote": 4,
        "downvote": 0,
        "race": "None / <MISSING>",
        "religion": "None / <MISSING>",
        "gender": "None / <MISSING>",
        "disability": False,
    },
    "Identity-Tagged Borderline Discussion": {
        "comment": "Wait, blaming all Muslim or Black residents in that neighborhood for local policy delays ignores the actual city budget data.",
        "post_id": 72,
        "if_1": 6,
        "if_2": 10,
        "upvote": 2,
        "downvote": 3,
        "race": "black",
        "religion": "muslim",
        "gender": "None / <MISSING>",
        "disability": False,
    },
    "High-Severity Aggression Example": {
        "comment": "What an absolute pathetic liar and thief, people like you deserve to be thrown out completely.",
        "post_id": 39,
        "if_1": 0,
        "if_2": 10,
        "upvote": 0,
        "downvote": 5,
        "race": "None / <MISSING>",
        "religion": "None / <MISSING>",
        "gender": "None / <MISSING>",
        "disability": False,
    },
}


@st.cache_resource
def _load_local_predictor(bundle_path: str) -> CommentCategoryPredictor | None:
    resolved = Path(bundle_path)
    if not resolved.exists():
        return None
    return CommentCategoryPredictor.from_path(resolved)


def _score_comment(
    payload: dict[str, Any],
    *,
    api_url: str,
    bundle_path: str,
) -> tuple[dict[str, Any] | None, str | None]:
    if api_url:
        try:
            resp = httpx.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=10.0)
            if resp.status_code == 200:
                return dict(resp.json()), f"FastAPI ({api_url})"
            return None, f"API returned HTTP {resp.status_code}: {resp.text}"
        except httpx.HTTPError as exc:
            # Fall back transparently to mounted local bundle if API container is unreachable
            predictor = _load_local_predictor(bundle_path)
            if predictor is None:
                return None, f"API unavailable ({exc}) and local bundle missing at {bundle_path}."
            return predictor.predict_one(payload), f"Local Bundle Fallback ({bundle_path})"

    predictor = _load_local_predictor(bundle_path)
    if predictor is None:
        return None, (
            f"Serving bundle not found at '{bundle_path}'. "
            "Export it via: uv run ccp-export-serving-bundle"
        )
    return predictor.predict_one(payload), f"Local ServingBundle ({bundle_path})"


def _normalize_tag(val: str) -> str | None:
    if val in {"None / <MISSING>", ""}:
        return None
    return val


def main() -> None:
    """Render two-tab interactive comment moderation and benchmark progression workbench."""
    st.set_page_config(
        page_title="Comment Category Prediction Workbench",
        layout="wide",
    )
    st.title("Comment Category Prediction: Moderation & Fairness Workbench")
    st.caption(
        "Two-tier production system: offline Grand Multimodal Ensemble (0.8826 CV / 0.88477 Public LB / "
        "0.87508 Private LB) + online pure-CPU SparseLinear tier (< 30 ms p95) with fairness review routing."
    )

    default_bundle = os.environ.get("CCP_SERVING_BUNDLE", str(DEFAULT_SERVING_BUNDLE_REL_PATH))
    default_api = os.environ.get("CCP_API_URL", "")

    with st.sidebar:
        st.header("Runtime Configuration")
        bundle_path = st.text_input("Serving Bundle Path", value=default_bundle)
        api_url = st.text_input("Optional FastAPI Base URL", value=default_api)
        st.markdown(
            "**Bundle Export Command:**\n"
            "`uv run ccp-export-serving-bundle`"
        )

    tab_live, tab_bench = st.tabs(
        ["Live Moderation & Fairness Routing", "Two-Tier Architecture & Verified Progression"]
    )

    with tab_live:
        preset_name = st.selectbox("Load Sample Scenario", list(_PRESETS.keys()))
        preset = _PRESETS[preset_name]

        with st.form("comment_scoring_form"):
            comment_text = st.text_area("Comment Text", value=preset["comment"], height=120)
            c1, c2, c3, c4, c5 = st.columns(5)
            post_id = c1.number_input("post_id", min_value=0, value=int(preset["post_id"]))
            if_1 = c2.number_input("if_1", min_value=0, value=int(preset["if_1"]))
            if_2 = c3.number_input("if_2", min_value=0, value=int(preset["if_2"]))
            upvote = c4.number_input("upvote", min_value=0, value=int(preset["upvote"]))
            downvote = c5.number_input("downvote", min_value=0, value=int(preset["downvote"]))

            t1, t2, t3, t4 = st.columns(4)
            race_opts = ["None / <MISSING>", "none", "white", "black", "asian", "latino", "other"]
            rel_opts = [
                "None / <MISSING>",
                "none",
                "christian",
                "muslim",
                "jewish",
                "atheist",
                "buddhist",
                "hindu",
                "other",
            ]
            gen_opts = ["None / <MISSING>", "none", "male", "female", "transgender", "other"]

            race = t1.selectbox("race", race_opts, index=race_opts.index(preset["race"]))
            religion = t2.selectbox("religion", rel_opts, index=rel_opts.index(preset["religion"]))
            gender = t3.selectbox("gender", gen_opts, index=gen_opts.index(preset["gender"]))
            disability = t4.checkbox("disability", value=bool(preset["disability"]))

            submitted = st.form_submit_button("Score Comment")

        if submitted:
            payload = {
                "comment": comment_text,
                "post_id": int(post_id),
                "if_1": int(if_1),
                "if_2": int(if_2),
                "upvote": int(upvote),
                "downvote": int(downvote),
                "race": _normalize_tag(race),
                "religion": _normalize_tag(religion),
                "gender": _normalize_tag(gender),
                "disability": bool(disability),
            }
            prediction, source_msg = _score_comment(
                payload,
                api_url=api_url.strip(),
                bundle_path=bundle_path.strip(),
            )
            if prediction is None:
                st.error(source_msg or "Prediction failed.")
            else:
                st.caption(f"Inference Source: {source_msg}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Predicted Class", prediction["predicted_label"])
                m2.metric("Confidence", f"{prediction['confidence']:.4f}")
                m3.metric("Top1 - Top2 Margin", f"{prediction['top1_top2_margin']:.4f}")
                m4.metric("CPU Latency", f"{prediction['latency_ms']:.2f} ms")

                if prediction["review_recommended"]:
                    st.warning(f"Human Review Recommended: {prediction['review_reason']}")
                else:
                    st.success(f"Auto-Decision Eligible: {prediction['review_reason']}")

                prob_df = pd.DataFrame(
                    [
                        {"class": f"Class {k}", "probability": v}
                        for k, v in prediction["probabilities"].items()
                    ]
                ).set_index("class")
                st.bar_chart(prob_df)
                st.dataframe(prob_df.T, use_container_width=True)

    with tab_bench:
        st.subheader("Two-Tier Production Architecture")
        batch_tier = VERIFIED_PROGRESSION_SUMMARY["serving_tiers"]["batch_tier"]
        online_tier = VERIFIED_PROGRESSION_SUMMARY["serving_tiers"]["online_cpu_tier"]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Tier 1: Offline Batch Multimodal Stack")
            st.write(batch_tier["name"])
            st.metric("5-Fold Locked CV Macro F1", f"{batch_tier['cv_macro_f1']:.4f}")
            st.metric("Kaggle Public LB / Private LB", "0.88477 / 0.87508")
            st.metric("10-Bin Calibration ECE", f"{batch_tier['ece_10_bins']:.4f}")

        with col_b:
            st.markdown("#### Tier 2: Online Pure-CPU Serving Engine")
            st.write(online_tier["name"])
            st.metric("5-Fold Nested CV Macro F1", f"{online_tier['cv_nested_macro_f1']:.4f}")
            st.metric(
                "Single-Comment CPU Latency",
                f"p50={online_tier['cpu_latency_p50_ms']:.2f} ms / p95={online_tier['cpu_latency_p95_ms']:.2f} ms",
            )
            st.metric("Memory Footprint", "Pure CPU scipy + sklearn (~0 GB GPU VRAM)")

        st.subheader("Verified End-to-End Model Progression (Locked 5-Fold CV & Leaderboard)")
        ms_df = pd.DataFrame(VERIFIED_PROGRESSION_SUMMARY["milestones"])
        st.dataframe(ms_df, use_container_width=True)
        chart_df = ms_df.set_index("stage")[["cv_macro_f1_raw", "cv_macro_f1_active"]]
        st.bar_chart(chart_df)

        st.subheader("Fairness-Aware Routing Policy (Operationalizing Identity Audit)")
        st.markdown(
            "- Subgroup error auditing surfaced elevated Class-1 false-positive rates (`25.0-26.9%` on "
            "`muslim`, `black`, and `white` slices vs. `3.4-3.7%` on `none`) driven by borderline Class 1 vs. Class 2 confusion.\n"
            "- Production responses evaluate `any_identity_tag` and `top1_top2_margin < 0.25` via `evaluate_fairness_review`, "
            "flagging borderline Class 1 / Class 2 identity-tagged predictions with `review_recommended=true` for human moderation."
        )


if __name__ == "__main__":
    main()
