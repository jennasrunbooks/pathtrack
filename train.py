"""Train PathTrack's served model and export it (spec §5.2, plan line 9).

    uv run python train.py              # or: make train
    uv run python train.py --out /tmp/x # write somewhere else, e.g. to compare runs

The model is the validation winner from ``notebook.ipynb`` (docs/decisions.md,
Dec 17): XGBoost on the aggregate features at T, one model for T = 1, 2 and 3 s,
predicting ``log(Mbps)``. Steps:

1. Load the committed Parquet and split it by network and time.
2. Fit the feature spec and the model on the training split; early stopping picks
   the number of trees on validation.
3. Export to ONNX and check ONNX Runtime against XGBoost on every validation row.
4. Score the served model and both baselines on validation, the test split and the
   ASN hold-out. This is the only place a trained model is scored on the last two;
   nothing is chosen from them.
5. Write ``models/model.onnx``, ``models/feature_spec.json`` and
   ``web/results.json``. Nothing is written if an earlier step fails.

Features, splits and metrics all come from the ``pathtrack`` package.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import xgboost as xgb
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from pathtrack import data, evaluation, features, models

ROOT = Path(__file__).resolve().parent
SEED = 42

# The tuned settings (notebook section 3.4, docs/decisions.md Dec 17). This is the
# only copy that training reads. n_estimators is a cap: early stopping on the
# validation log-scale MAE ends training (322 trees kept).
XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:absoluteerror",
    "learning_rate": 0.1,
    "max_depth": 8,
    "min_child_weight": 1,
    "n_estimators": 5_000,
    "early_stopping_rounds": 50,
    "eval_metric": "mae",
    "tree_method": "hist",
    "random_state": SEED,
}

MODEL_NAME = "xgb"
SERVED = "served"  # the served model's key in results.json
INPUT_NAME, OUTPUT_NAME = "x", "log_mbps"
PARITY_TOLERANCE = 1e-4  # max |ONNX − XGBoost|, in log(Mbps)

# What the model depends on: uncommitted changes here mark model_version "-dirty".
SOURCE_PATHS = ("train.py", "src", "data", "pyproject.toml", "uv.lock")

Tables = dict[float, data.FeatureTable]  # T (s) → the kept rows of one split


@dataclass(frozen=True)
class Trained:
    """The fitted model and the feature spec its inputs were encoded with."""

    model: xgb.XGBRegressor
    spec: dict[str, Any]

    @property
    def n_trees(self) -> int:
        """Trees used for prediction: up to the best early-stopping round."""
        return int(self.model.best_iteration) + 1


# --- Features and training ----------------------------------------------------------


def tables_by_t(
    tests: pd.DataFrame, snaps_by_id: Mapping[str, features.Snapshots]
) -> Tables:
    """Features and exclusion counts of one split at T = 1, 2 and 3 s."""
    return {T: data.features_table(tests, snaps_by_id, T) for T in features.T_VALUES}


def design(table: data.FeatureTable, spec: Mapping[str, Any]) -> np.ndarray:
    """Model input for one table: float32 ``(rows, len(aggregate_features))``.

    float32 because that's what ONNX Runtime takes when serving; XGBoost stores
    its inputs and split thresholds in float32 too.
    """
    rows = [
        features.encode(row, country, spec)[1]
        for row, country in zip(table.rows, table.countries, strict=True)
    ]
    return np.asarray(rows, dtype=np.float32)


def stacked(tables: Tables, spec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(X, y)`` with the rows of every T stacked; ``y`` is ``log(Mbps)``."""
    X = np.concatenate([design(tables[T], spec) for T in features.T_VALUES])
    y = np.concatenate([np.log(tables[T].y_mbps) for T in features.T_VALUES])
    return X, y


def fit(train_tests: pd.DataFrame, train: Tables, validation: Tables) -> Trained:
    """Fit the feature spec and XGBoost on train; early-stop on validation.

    ``train_tests`` is the training split's tests table, for the country list.
    """
    per_t = [train[T] for T in features.T_VALUES]
    spec = features.fit_feature_spec(
        [row for table in per_t for row in table.rows],
        data.countries_of(train_tests),
        [test_id for table in per_t for test_id in table.ids],
    )
    X_train, y_train = stacked(train, spec)
    X_val, y_val = stacked(validation, spec)
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return Trained(model=model, spec=spec)


# --- ONNX ---------------------------------------------------------------------------


def export_onnx(trained: Trained) -> bytes:
    """The model as ONNX: ``x`` float32 ``(batch, n)`` → ``log_mbps`` ``(batch, 1)``.

    Only the trees up to the best early-stopping round are exported.
    """
    n_inputs = len(trained.spec["aggregate_features"])
    proto = convert_xgboost(
        trained.model,
        name="pathtrack_xgb",
        initial_types=[(INPUT_NAME, FloatTensorType([None, n_inputs]))],
    )
    # The converter always calls its output "variable".
    old = proto.graph.output[0].name
    proto.graph.output[0].name = OUTPUT_NAME
    for node in proto.graph.node:
        for i, name in enumerate(node.output):
            if name == old:
                node.output[i] = OUTPUT_NAME
    onnx.checker.check_model(proto)
    return proto.SerializeToString()


def predict_onnx(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    """``log(Mbps)`` per row of ``X`` (float32), from ONNX Runtime."""
    out = session.run([OUTPUT_NAME], {INPUT_NAME: X})[0]
    return np.asarray(out, dtype=np.float64).reshape(-1)


def parity_gap(trained: Trained, session: ort.InferenceSession, X: np.ndarray) -> float:
    """Largest ``|ONNX Runtime − XGBoost|`` over the rows of ``X``, in log(Mbps)."""
    return float(np.max(np.abs(predict_onnx(session, X) - trained.model.predict(X))))


# --- Scoring ------------------------------------------------------------------------


def score(
    tables: Tables, session: ort.InferenceSession, spec: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """``evaluation.report_by_t`` rows for one set: served model and baselines.

    The served model is scored through ONNX Runtime, so the numbers describe the
    file that is deployed.
    """
    preds: dict[str, dict[float, np.ndarray]] = {
        SERVED: {},
        "baseline_a": {},
        "baseline_b": {},
    }
    for T, table in tables.items():
        aggregates = np.array([row.aggregate for row in table.rows])
        preds[SERVED][T] = np.exp(predict_onnx(session, design(table, spec)))
        preds["baseline_a"][T] = models.baseline_a(aggregates)
        preds["baseline_b"][T] = models.baseline_b(aggregates)
    return {
        name: evaluation.report_by_t(
            {T: (tables[T].y_mbps, by_t[T], tables[T].exclusions) for T in tables}
        )
        for name, by_t in preds.items()
    }


def expected_error(validation: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The API's ``expected_error`` per T: validation MdRE of the served model."""
    return {
        f"{row['T']:g}": {
            "median_rel": row["mdre"],
            "source": f"validation, T={row['T']:g}s",
        }
        for row in validation
    }


# --- Outputs ------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    """Output of a git command in the repo, or ``None`` if git can't answer."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def model_version(now: datetime) -> str:
    """Date, model and short commit, e.g. ``2026.12.24-xgb-a41c09`` (spec §6).

    Ends in ``-dirty`` if the code or data had uncommitted changes, and has
    ``nogit`` for the commit outside a git clone.
    """
    sha = _git("rev-parse", "HEAD")
    version = f"{now:%Y.%m.%d}-{MODEL_NAME}-{sha[:6] if sha else 'nogit'}"
    return f"{version}-dirty" if _git("status", "-s", "--", *SOURCE_PATHS) else version


def _rounded(value: Any) -> Any:
    """``value`` with every float rounded to 6 decimals, for a readable JSON file."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_outputs(
    out: Path, onnx_bytes: bytes, spec: dict[str, Any], results: dict[str, Any]
) -> list[Path]:
    """Write the three artifacts under ``out``; returns their paths."""
    contents = {
        out / "models" / "model.onnx": onnx_bytes,
        out / "models" / "feature_spec.json": _json(spec).encode(),
        out / "web" / "results.json": _json(_rounded(results)).encode(),
    }
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return list(contents)


def print_results(sets: Mapping[str, Mapping[str, list[dict[str, Any]]]]) -> None:
    """The results table: MdRE per T for every set and model."""
    heads = "".join(f"{f'T={T:g}s':>8}" for T in features.T_VALUES)
    print(f"\nMedian relative error\n{'set':<24}{'model':<12}{heads}")
    for set_name, by_model in sets.items():
        for name, rows in by_model.items():
            cells = "".join(f"{100 * row['mdre']:>7.1f}%" for row in rows)
            print(f"{set_name:<24}{name:<12}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the served model.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT,
        help="directory for models/ and web/ (default: the repo root)",
    )
    args = parser.parse_args()
    start = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - start:5.1f} s] {message}", flush=True)

    now = datetime.now(UTC)
    version = model_version(now)
    log(f"training {version}")
    sets = evaluation.split(data.load_tests())
    snaps_by_id = data.snapshots_by_test(data.load_snapshots())

    train_tables = tables_by_t(sets["train"], snaps_by_id)
    val_tables = tables_by_t(sets["validation"], snaps_by_id)
    log("built train and validation features")
    trained = fit(sets["train"], train_tables, val_tables)
    log(f"trained XGBoost: {trained.n_trees} trees")

    onnx_bytes = export_onnx(trained)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    gap = parity_gap(trained, session, stacked(val_tables, trained.spec)[0])
    if gap > PARITY_TOLERANCE:
        raise RuntimeError(f"ONNX differs from XGBoost by {gap:.2g} in log(Mbps)")
    log(f"exported ONNX: at most {gap:.1e} from XGBoost in log(Mbps)")

    reports = {"validation": score(val_tables, session, trained.spec)}
    for name in ("test", "asn_holdout", "asn_holdout_ex_largest"):
        tables = tables_by_t(sets[name], snaps_by_id)
        reports[name] = score(tables, session, trained.spec)
    log("scored validation, test and the ASN hold-out")

    results = {
        "model_version": version,
        "expected_error": expected_error(reports["validation"][SERVED]),
        "model": {
            "name": "XGBoost",
            "params": XGB_PARAMS,
            "n_trees": trained.n_trees,
            "n_train_rows": trained.spec["n_train_rows"],
        },
        "trained_on": {
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
        },
        "asn_holdout": asdict(evaluation.holdout_summary(sets["asn_holdout"])),
        "sets": reports,
    }
    paths = write_outputs(args.out, onnx_bytes, trained.spec, results)
    print_results(reports)
    print()
    log("wrote " + ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
