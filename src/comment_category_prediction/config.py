"""Configuration constants and path/CV contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

NUMERIC_COLUMNS: tuple[str, ...] = (
    "post_id",
    "emoticon_1",
    "emoticon_2",
    "emoticon_3",
    "upvote",
    "downvote",
    "if_1",
    "if_2",
)

NON_NEGATIVE_COUNT_COLUMNS: tuple[str, ...] = (
    "emoticon_1",
    "emoticon_2",
    "emoticon_3",
    "upvote",
    "downvote",
    "if_1",
    "if_2",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("race", "religion", "gender")
BOOLEAN_COLUMNS: tuple[str, ...] = ("disability",)
TEXT_COLUMN: str = "comment"
DATE_COLUMN: str = "created_date"
TARGET_COLUMN: str = "label"
VALID_LABELS: tuple[int, ...] = (0, 1, 2, 3)

TEST_COLUMNS: tuple[str, ...] = (
    "created_date",
    "post_id",
    "emoticon_1",
    "emoticon_2",
    "emoticon_3",
    "upvote",
    "downvote",
    "if_1",
    "if_2",
    "race",
    "religion",
    "gender",
    "disability",
    "comment",
)

TRAIN_COLUMNS: tuple[str, ...] = (*TEST_COLUMNS, TARGET_COLUMN)
SAMPLE_COLUMNS: tuple[str, ...] = ("ID", "label")


@dataclass(frozen=True)
class ForensicsPaths:
    """Resolved workspace paths for raw data validation, forensics audits, and CV artifacts."""

    root: Path
    raw_dir: Path
    train_path: Path
    test_path: Path
    sample_path: Path
    processed_dir: Path
    folds_path: Path
    artifacts_dir: Path
    forensics_path: Path
    diversity_path: Path
    configs_dir: Path
    manifest_path: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> ForensicsPaths:
        """Construct forensics and CV paths relative to repository root."""
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        raw_dir = base / "data" / "raw"
        processed_dir = base / "data" / "processed"
        artifacts_dir = base / "artifacts" / "forensics"
        configs_dir = base / "configs"
        return cls(
            root=base,
            raw_dir=raw_dir,
            train_path=raw_dir / "train.csv",
            test_path=raw_dir / "test.csv",
            sample_path=raw_dir / "Sample.csv",
            processed_dir=processed_dir,
            folds_path=processed_dir / "train_folds.parquet",
            artifacts_dir=artifacts_dir,
            forensics_path=artifacts_dir / "forensics_summary.json",
            diversity_path=artifacts_dir / "diversity_audit.json",
            configs_dir=configs_dir,
            manifest_path=configs_dir / "cv_manifest.json",
        )


@dataclass(frozen=True)
class CVConfig:
    """Locked cross-validation contract parameters."""

    n_splits: int = 5
    random_state: int = 42
    strategy: str = "StratifiedGroupKFold"
    group_key: str = "canonical_comment_hash"
    stratify_target: str = "label"
    denoise_long_singletons: bool = True
    min_corpus_size_for_denoise: int = 1000


@dataclass(frozen=True)
class ClassicalPaths:
    """Resolved workspace paths for classical ML checkpoints, OOF/test arrays, and summaries."""

    root: Path
    train_path: Path
    test_path: Path
    sample_path: Path
    folds_path: Path
    manifest_path: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    summary_path: Path
    error_analysis_path: Path
    stack_oof_path: Path
    stack_test_path: Path
    stack_summary_path: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> ClassicalPaths:
        """Construct classical modeling paths relative to repository root."""
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        fp = ForensicsPaths.from_root(base)
        artifacts_dir = base / "artifacts" / "classical"
        return cls(
            root=base,
            train_path=fp.train_path,
            test_path=fp.test_path,
            sample_path=fp.sample_path,
            folds_path=fp.folds_path,
            manifest_path=fp.manifest_path,
            artifacts_dir=artifacts_dir,
            checkpoints_dir=artifacts_dir / "checkpoints",
            summary_path=artifacts_dir / "classical_benchmark_summary.json",
            error_analysis_path=artifacts_dir / "error_analysis_summary.json",
            stack_oof_path=artifacts_dir / "classical_stack_oof.npy",
            stack_test_path=artifacts_dir / "classical_stack_test.npy",
            stack_summary_path=artifacts_dir / "classical_stack_summary.json",
        )


@dataclass(frozen=True)
class DLPaths:
    """Resolved workspace paths for deep learning checkpoints, OOF/test arrays, and summaries."""

    root: Path
    train_path: Path
    test_path: Path
    sample_path: Path
    folds_path: Path
    manifest_path: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    grand_oof_path: Path
    grand_test_path: Path
    grand_summary_path: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> DLPaths:
        """Construct deep learning modeling paths relative to repository root."""
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        fp = ForensicsPaths.from_root(base)
        artifacts_dir = base / "artifacts" / "dl"
        return cls(
            root=base,
            train_path=fp.train_path,
            test_path=fp.test_path,
            sample_path=fp.sample_path,
            folds_path=fp.folds_path,
            manifest_path=fp.manifest_path,
            artifacts_dir=artifacts_dir,
            checkpoints_dir=artifacts_dir / "checkpoints",
            grand_oof_path=artifacts_dir / "grand_ensemble_oof.npy",
            grand_test_path=artifacts_dir / "grand_ensemble_test.npy",
            grand_summary_path=artifacts_dir / "grand_ensemble_summary.json",
        )


DEFAULT_SERVING_BUNDLE_REL_PATH: Path = Path("models") / "serving_bundle.joblib"
SERVING_FEATURE_SCHEMA_VERSION: str = "2.0"


@dataclass(frozen=True)
class ServingPaths:
    """Resolved workspace paths for exporting and loading the pure-CPU serving bundle."""

    root: Path
    train_path: Path
    folds_path: Path
    manifest_path: Path
    classical_summary_path: Path
    classical_stack_summary_path: Path
    dl_grand_summary_path: Path
    models_dir: Path
    bundle_path: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> ServingPaths:
        """Construct serving artifact paths relative to repository root."""
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        fp = ForensicsPaths.from_root(base)
        cp = ClassicalPaths.from_root(base)
        dp = DLPaths.from_root(base)
        models_dir = base / "models"
        return cls(
            root=base,
            train_path=fp.train_path,
            folds_path=fp.folds_path,
            manifest_path=fp.manifest_path,
            classical_summary_path=cp.summary_path,
            classical_stack_summary_path=cp.stack_summary_path,
            dl_grand_summary_path=dp.grand_summary_path,
            models_dir=models_dir,
            bundle_path=base / DEFAULT_SERVING_BUNDLE_REL_PATH,
        )
