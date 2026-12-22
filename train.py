"""Train PathTrack's served model and export it (spec §5.2, plan line 9).

    uv run python train.py              # or: make train
    uv run python train.py --all-models # or: make train-all; adds ridge, MLP, GRU
    uv run python train.py --out /tmp/x # write somewhere else, e.g. to compare runs

The model is the validation winner from ``notebook.ipynb`` (docs/decisions.md,
Dec 17): XGBoost on the aggregate features at T, one model for T = 1, 2 and 3 s,
predicting ``log(Mbps)``. Steps:

1. Load the committed Parquet and split it by network and time.
2. Fit the feature spec and the model on the training split; early stopping picks
   the number of trees on validation.
3. Train the early-stop classifier (notebook section 5): the probability that the
   model's error at T is within ±15%. It isn't served yet.
4. Export both to ONNX and check ONNX Runtime against XGBoost on every validation
   row. Check the classifier's validation figures against the notebook's.
5. Score the served model and both baselines on validation, the test split and the
   ASN hold-out. This is the only place a trained model is scored on the last two;
   nothing is chosen from them. ``--all-models`` also trains and scores ridge, the
   MLP and the GRU with their tuned settings; a default run keeps the scores they
   already have in ``web/results.json``. The early-stop classifier is scored on the
   same sets, at two thresholds chosen on validation.
6. Write ``models/model.onnx``, ``models/stop.onnx``, ``models/feature_spec.json``
   and ``web/results.json``. Nothing is written if an earlier step fails.

Features, splits and metrics all come from the ``pathtrack`` package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import xgboost as xgb
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.linear_model import Ridge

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

# The early-stop classifier (notebook section 5, docs/decisions.md Dec 21): the
# regressor's settings, with early stopping on validation log loss.
STOP_PARAMS: dict[str, Any] = XGB_PARAMS | {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
}
STOP_OUTPUT_NAME = "probabilities"
CROSSFIT_FOLDS = 5
# Both chosen on validation, and fixed: saves the bytes of a fixed T = 2 s; and
# the most bytes at a median error of at most 19% (TurboTest's headline error).
STOP_THRESHOLDS = (0.49, 0.11)
# Validation figures from notebook section 5.2 and, for bytes_saved_at_t,
# docs/decisions.md (Dec 21), rounded to 0.1 points. Keys as in stop_policies().
STOP_NOTEBOOK: dict[str, dict[str, float]] = {
    "head_0.49": {
        "stopped": 0.697,
        "bytes_saved": 0.787,
        "bytes_saved_at_t": 0.764,
        "over_15": 0.331,
        "mdre": 0.043,
    },
    "head_0.11": {
        "stopped": 0.985,
        "bytes_saved": 0.906,
        "bytes_saved_at_t": 0.881,
        "over_15": 0.568,
        "mdre": 0.188,
    },
    "fixed_1s": {
        "stopped": 0.913,
        "bytes_saved": 0.871,
        "bytes_saved_at_t": 0.848,
        "over_15": 0.585,
        "mdre": 0.173,
    },
    "fixed_2s": {
        "stopped": 0.987,
        "bytes_saved": 0.783,
        "bytes_saved_at_t": 0.756,
        "over_15": 0.452,
        "mdre": 0.123,
    },
    "fixed_3s": {
        "stopped": 0.976,
        "bytes_saved": 0.654,
        "bytes_saved_at_t": 0.627,
        "over_15": 0.383,
        "mdre": 0.092,
    },
}
STOP_TOLERANCE = 0.01  # 1 percentage point; other platforms grow other trees

# The other models' tuned settings (docs/decisions.md, Dec 17), for --all-models.
# The networks use 2 threads, as in the notebook, so results match it.
RIDGE_ALPHA = 1_000.0
NN_THREADS = 2
NN_CONFIGS = {
    "mlp": models.NNConfig("mlp", size=64, lr=1e-2, huber_delta=0.1),
    "gru": models.NNConfig("gru", size=32, lr=1e-3, huber_delta=0.1),
}

Tables = dict[float, data.FeatureTable]  # T (s) → the kept rows of one split
Predictor = Callable[[data.FeatureTable], np.ndarray]  # → log(Mbps) per kept row
Reports = dict[str, dict[str, list[dict[str, Any]]]]  # set → model → row per T


@dataclass(frozen=True)
class Trained:
    """The fitted model and the feature spec its inputs were encoded with."""

    model: xgb.XGBRegressor
    spec: dict[str, Any]

    @property
    def n_trees(self) -> int:
        """Trees used for prediction: up to the best early-stopping round."""
        return int(self.model.best_iteration) + 1


@dataclass(frozen=True)
class Previous:
    """An earlier run's ``results.json`` and ``feature_spec.json``."""

    results: dict[str, Any]
    spec: dict[str, Any]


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


# --- The early-stop classifier ------------------------------------------------------


def _within_15(y_log: np.ndarray, pred_log: np.ndarray) -> np.ndarray:
    """1 where a prediction is within ±15% of the final Mbps, else 0."""
    rel = evaluation.relative_errors(np.exp(y_log), np.exp(pred_log))
    return (rel <= evaluation.WITHIN).astype(int)


def fit_stop(
    trained: Trained, train_tests: pd.DataFrame, train: Tables, validation: Tables
) -> xgb.XGBClassifier:
    """Fit the classifier of "the regressor's error at T is within ±15%".

    Training labels come from cross-fitted predictions (each block of dates is
    predicted by a regressor trained on the other blocks), because the regressor's
    errors on its own training rows are too small. Early-stops on validation.
    """
    X, y = stacked(train, trained.spec)
    X_val, y_val = stacked(validation, trained.spec)
    date_of = dict(zip(train_tests["id"], train_tests["date"], strict=True))
    fold = evaluation.date_folds(
        [date_of[i] for T in features.T_VALUES for i in train[T].ids], CROSSFIT_FOLDS
    )
    # The regressor's settings and number of trees, with nothing to early-stop on.
    params = {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"}
    params["n_estimators"] = trained.n_trees
    crossfit = np.empty(len(y))
    for k in range(CROSSFIT_FOLDS):
        held = fold == k
        model = xgb.XGBRegressor(**params).fit(X[~held], y[~held])
        crossfit[held] = model.predict(X[held])

    stop = xgb.XGBClassifier(**STOP_PARAMS)
    val_labels = _within_15(y_val, trained.model.predict(X_val))
    stop.fit(X, _within_15(y, crossfit), eval_set=[(X_val, val_labels)], verbose=False)
    return stop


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


def export_stop_onnx(stop: xgb.XGBClassifier) -> bytes:
    """The classifier as ONNX: ``x`` float32 ``(batch, n)`` → ``probabilities``.

    ``probabilities`` is ``(batch, 2)``; column 1 is P(error within ±15%). The
    converter's other output, ``label``, applies a 0.5 cut we don't use.
    """
    proto = convert_xgboost(
        stop,
        name="pathtrack_stop",
        initial_types=[(INPUT_NAME, FloatTensorType([None, stop.n_features_in_]))],
    )
    onnx.checker.check_model(proto)
    return proto.SerializeToString()


def predict_stop_onnx(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    """P(error within ±15%) per row of ``X`` (float32), from ONNX Runtime."""
    out = session.run([STOP_OUTPUT_NAME], {INPUT_NAME: X})[0]
    return np.asarray(out, dtype=np.float64)[:, 1]


def stop_parity_gap(
    stop: xgb.XGBClassifier, session: ort.InferenceSession, X: np.ndarray
) -> float:
    """Largest ``|ONNX Runtime − XGBoost|`` over the rows of ``X``, as probability."""
    expected = stop.predict_proba(X)[:, 1]
    return float(np.max(np.abs(predict_stop_onnx(session, X) - expected)))


def predict_onnx(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    """``log(Mbps)`` per row of ``X`` (float32), from ONNX Runtime."""
    out = session.run([OUTPUT_NAME], {INPUT_NAME: X})[0]
    return np.asarray(out, dtype=np.float64).reshape(-1)


def parity_gap(trained: Trained, session: ort.InferenceSession, X: np.ndarray) -> float:
    """Largest ``|ONNX Runtime − XGBoost|`` over the rows of ``X``, in log(Mbps)."""
    return float(np.max(np.abs(predict_onnx(session, X) - trained.model.predict(X))))


# --- The other models (--all-models) ------------------------------------------------


def nn_inputs(
    tables: list[data.FeatureTable], spec: Mapping[str, Any]
) -> models.NNData:
    """:class:`models.NNData` for the rows of the given tables, stacked in order."""
    names = list(spec["aggregate_features"])
    static = [i for i, n in enumerate(names) if n == "T" or n.startswith("country_")]
    encoded = [
        features.encode(row, country, spec)
        for table in tables
        for row, country in zip(table.rows, table.countries, strict=True)
    ]
    seq, lengths = models.pad_sequences([s for s, _ in encoded])
    agg = np.asarray([a for _, a in encoded], dtype=np.float32)
    y = np.concatenate([np.log(table.y_mbps) for table in tables])
    return models.NNData(
        y=y.astype(np.float32),
        agg=agg,
        seq=seq,
        lengths=lengths,
        static=agg[:, static].copy(),
    )


def validation_key(validation: Tables) -> Callable[[np.ndarray], tuple[float, float]]:
    """The networks' early-stopping rule: MdRE at T = 1 s, then at T = 2 s.

    The returned function takes stacked validation predictions in log(Mbps).
    """
    ends = np.cumsum([len(validation[T].rows) for T in features.T_VALUES])

    def key(pred_log: np.ndarray) -> tuple[float, float]:
        at_1, at_2, _ = np.split(np.exp(pred_log), ends[:-1])
        return (
            evaluation.metrics(validation[1.0].y_mbps, at_1).mdre,
            evaluation.metrics(validation[2.0].y_mbps, at_2).mdre,
        )

    return key


def fit_other_models(
    train: Tables, validation: Tables, spec: Mapping[str, Any]
) -> tuple[dict[str, Predictor], dict[str, dict[str, Any]]]:
    """Train ridge, the MLP and the GRU with their tuned settings (seed 42).

    Returns their predictors and, for ``results.json``, each model's settings.
    They are trained for the results table only; none of them is served.
    """
    X, y = stacked(train, spec)
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(X.astype(np.float64), y)
    predictors: dict[str, Predictor] = {
        "ridge": lambda table: ridge.predict(design(table, spec).astype(np.float64))
    }
    info: dict[str, dict[str, Any]] = {"ridge": {"params": {"alpha": RIDGE_ALPHA}}}

    torch.set_num_threads(NN_THREADS)
    nn_train = nn_inputs([train[T] for T in features.T_VALUES], spec)
    nn_val = nn_inputs([validation[T] for T in features.T_VALUES], spec)
    key = validation_key(validation)
    for name, cfg in NN_CONFIGS.items():
        result = models.fit(cfg, nn_train, nn_val, key, seed=SEED)
        predictors[name] = _nn_predictor(result.model, spec)
        info[name] = {
            "params": asdict(cfg) | {"seed": SEED},
            "best_epoch": result.best_epoch,
        }
    return predictors, info


def _nn_predictor(network: torch.nn.Module, spec: Mapping[str, Any]) -> Predictor:
    return lambda table: models.predict(network, nn_inputs([table], spec))


def _same_spec(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """True if two feature specs agree, up to rounding in the means and stds."""
    if old.keys() != new.keys():
        return False
    for key, value in new.items():
        if key.endswith(("_mean", "_std")):
            if len(old[key]) != len(value) or not np.allclose(
                old[key], value, rtol=1e-6, atol=1e-9
            ):
                return False
        elif old[key] != value:
            return False
    return True


def keep_other_models(
    previous: Previous | None, reports: Reports, spec: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Copy the other models' scores from a previous run into ``reports``.

    Lets a default run refresh the served model without losing them. Returns their
    settings. Raises ``RuntimeError`` if the feature spec, or either baseline's
    scores on any set, differ from that run: then the data or features changed, and
    the old scores are no longer comparable. A feature change that leaves every
    training mean and std as it was, and both baselines, isn't detected.
    """
    info = previous.results.get("other_models", {}) if previous else {}
    if not previous or not info:
        return {}
    stale = [] if _same_spec(previous.spec, spec) else ["feature spec"]
    for set_name, by_model in reports.items():
        old = previous.results["sets"][set_name]
        for name in BASELINES:
            for before, now in zip(old[name], by_model[name], strict=True):
                if before["n"] != now["n"] or abs(before["mdre"] - now["mdre"]) > 1e-5:
                    stale.append(f"{name} on {set_name} at T={now['T']:g}s")
    if stale:
        raise RuntimeError(
            "the data or features changed since ridge, the MLP and the GRU were "
            f"scored ({', '.join(stale)}). Run train.py --all-models."
        )
    for set_name, by_model in reports.items():
        by_model.update({n: previous.results["sets"][set_name][n] for n in info})
    return dict(info)


# --- Scoring ------------------------------------------------------------------------


def served_predictor(
    session: ort.InferenceSession, spec: Mapping[str, Any]
) -> Predictor:
    """The served model, run through ONNX Runtime.

    Scoring uses this, so the numbers describe the file that is deployed.
    """
    return lambda table: predict_onnx(session, design(table, spec))


def _aggregates(table: data.FeatureTable) -> np.ndarray:
    return np.array([row.aggregate for row in table.rows])


BASELINES: dict[str, Predictor] = {
    "baseline_a": lambda table: np.log(models.baseline_a(_aggregates(table))),
    "baseline_b": lambda table: np.log(models.baseline_b(_aggregates(table))),
}


def score(
    tables: Tables, predictors: Mapping[str, Predictor]
) -> dict[str, list[dict[str, Any]]]:
    """``evaluation.report_by_t`` rows of one set, for each model."""
    return {
        name: evaluation.report_by_t(
            {
                T: (table.y_mbps, np.exp(predict(table)), table.exclusions)
                for T, table in tables.items()
            }
        )
        for name, predict in predictors.items()
    }


def breakdowns(
    tables: Tables, predictors: Mapping[str, Predictor], countries: list[str]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Error by final-throughput bucket and by country, per model and T."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {
        "by_throughput_mbps": {name: [] for name in predictors},
        "by_country": {name: [] for name in predictors},
    }
    for T, table in tables.items():
        groupings = {
            "by_throughput_mbps": (
                evaluation.throughput_buckets(table.y_mbps),
                list(evaluation.THROUGHPUT_BUCKETS),
            ),
            "by_country": (table.countries, countries),
        }
        for name, predict in predictors.items():
            pred = np.exp(predict(table))
            for kind, (group_of, groups) in groupings.items():
                out[kind][name] += [
                    {"T": T, **row}
                    for row in evaluation.report_by_group(
                        table.y_mbps, pred, group_of, groups
                    )
                ]
    return out


def top_countries(tests: pd.DataFrame, n: int = 10) -> list[str]:
    """The ``n`` countries with the most tests; ties broken by code."""
    counts = Counter(c for c in data.countries_of(tests) if c)
    return sorted(counts, key=lambda c: (-counts[c], c))[:n]


def bytes_by_t(
    tables: Tables,
    tests: pd.DataFrame,
    snaps_by_id: Mapping[str, features.Snapshots],
) -> list[dict[str, Any]]:
    """Share of the full test's bytes sent by each T, over the tests kept at T."""
    return [
        {
            "T": T,
            "n": len(table.ids),
            **evaluation.bytes_share(*data.bytes_sent(table, tests, snaps_by_id)),
        }
        for T, table in tables.items()
    ]


@dataclass(frozen=True)
class StopInputs:
    """One set's early-stop inputs: a row per test, a column per T.

    NaN where the test is excluded at T. Bytes are counted at the last snapshot
    at or before T (``bytes_last``) and estimated at exactly T (``bytes_at_t``).
    """

    y_mbps: np.ndarray  # (n_tests,), final throughput
    final_bytes: np.ndarray  # (n_tests,)
    p_within: np.ndarray
    rel_err: np.ndarray
    bytes_last: np.ndarray
    bytes_at_t: np.ndarray


def stop_inputs(
    tables: Tables,
    tests: pd.DataFrame,
    snaps_by_id: Mapping[str, features.Snapshots],
    served: Predictor,
    p_within: Predictor,
) -> StopInputs:
    """Predictions, errors and bytes of every test in ``tests`` at every T.

    ``p_within`` returns the classifier's probability per kept row.
    """
    row_of = {test_id: i for i, test_id in enumerate(tests["id"])}
    shape = (len(tests), len(features.T_VALUES))
    p, err, last, at_t = (np.full(shape, np.nan) for _ in range(4))
    for col, T in enumerate(features.T_VALUES):
        table = tables[T]
        rows = [row_of[i] for i in table.ids]
        p[rows, col] = p_within(table)
        err[rows, col] = evaluation.relative_errors(table.y_mbps, np.exp(served(table)))
        last[rows, col] = data.bytes_sent(table, tests, snaps_by_id)[0]
        at_t[rows, col] = data.bytes_at_exactly_t(table, tests, snaps_by_id)
    return StopInputs(
        y_mbps=tests["mean_throughput_mbps"].to_numpy(dtype=np.float64),
        final_bytes=tests["final_bytes_acked"].to_numpy(dtype=np.float64),
        p_within=p,
        rel_err=err,
        bytes_last=last,
        bytes_at_t=at_t,
    )


def _stop_metrics(
    x: StopInputs, p: np.ndarray, threshold: float, rows: np.ndarray | slice
) -> dict[str, Any]:
    """``evaluation.early_stop_metrics`` over ``rows``, with bytes both ways."""
    last, at_t = (
        asdict(
            evaluation.early_stop_metrics(
                p[rows], x.rel_err[rows], sent[rows], x.final_bytes[rows], threshold
            )
        )
        for sent in (x.bytes_last, x.bytes_at_t)
    )
    out = last | {f"{k}_at_t": at_t[k] for k in ("bytes_saved", "bytes_saved_mean")}
    # No test stopped: the shares and errors of stopped tests don't exist.
    return {k: None if v != v else v for k, v in out.items() if k != "threshold"}


def stop_policies(x: StopInputs) -> dict[str, dict[str, Any]]:
    """Each early-stop threshold next to stopping every test at a fixed T.

    A test that is excluded at the fixed T runs to the end.
    """
    everything = slice(None)
    out = {
        f"head_{th:g}": {
            "threshold": th,
            **_stop_metrics(x, x.p_within, th, everything),
        }
        for th in STOP_THRESHOLDS
    }
    for col, T in enumerate(features.T_VALUES):
        always = np.full_like(x.p_within, np.nan)
        always[~np.isnan(x.rel_err[:, col]), col] = 1.0
        out[f"fixed_{T:g}s"] = {"T": T, **_stop_metrics(x, always, 0.5, everything)}
    return out


def stop_by_throughput(x: StopInputs, threshold: float) -> list[dict[str, Any]]:
    """The head at ``threshold`` within each final-throughput bucket.

    ``share_of_bytes`` is the bucket's part of all the bytes the full tests sent.
    """
    group_of = np.asarray(evaluation.throughput_buckets(x.y_mbps))
    return [
        {
            "group": group,
            **_stop_metrics(x, x.p_within, threshold, group_of == group),
            "share_of_bytes": float(
                x.final_bytes[group_of == group].sum() / x.final_bytes.sum()
            ),
        }
        for group in evaluation.THROUGHPUT_BUCKETS
        if (group_of == group).any()
    ]


def check_stop_validation(policies: Mapping[str, Mapping[str, Any]]) -> float:
    """Largest gap between validation ``policies`` and the notebook's figures.

    Raises ``RuntimeError`` if any is more than ``STOP_TOLERANCE`` away.
    """
    gaps = {
        f"{policy} {key}": abs(policies[policy][key] - value)
        for policy, expected in STOP_NOTEBOOK.items()
        for key, value in expected.items()
    }
    worst = max(gaps, key=lambda name: gaps[name])
    if gaps[worst] > STOP_TOLERANCE:
        raise RuntimeError(
            f"early-stop validation figures differ from the notebook: {worst} is "
            f"{100 * gaps[worst]:.2f} points away (limit {100 * STOP_TOLERANCE:g})"
        )
    return gaps[worst]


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


def model_version(now: datetime, onnx_bytes: bytes) -> str:
    """Training date, model and content hash, e.g. ``2026.12.24-xgb-a41c09``.

    The hash is the first 6 characters of the SHA-256 of ``models/model.onnx``, so
    anyone can check which file a version names (``sha256sum models/model.onnx``).
    """
    digest = hashlib.sha256(onnx_bytes).hexdigest()
    return f"{now:%Y.%m.%d}-{MODEL_NAME}-{digest[:6]}"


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
    out: Path,
    onnx_bytes: bytes,
    stop_bytes: bytes,
    spec: dict[str, Any],
    results: dict[str, Any],
) -> list[Path]:
    """Write the four artifacts under ``out``; returns their paths."""
    contents = {
        out / "models" / "model.onnx": onnx_bytes,
        out / "models" / "stop.onnx": stop_bytes,
        out / "models" / "feature_spec.json": _json(spec).encode(),
        out / "web" / "results.json": _json(_rounded(results)).encode(),
    }
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return list(contents)


def read_previous(out: Path) -> Previous | None:
    """The run to keep other models' scores from: ``out``'s, else the repo's."""
    for root in (out, ROOT):
        results = root / "web" / "results.json"
        spec = root / "models" / "feature_spec.json"
        if results.is_file() and spec.is_file():
            return Previous(
                json.loads(results.read_text()), json.loads(spec.read_text())
            )
    return None


def print_results(sets: Mapping[str, Mapping[str, list[dict[str, Any]]]]) -> None:
    """The results table: MdRE per T for every set and model."""
    heads = "".join(f"{f'T={T:g}s':>8}" for T in features.T_VALUES)
    print(f"\nMedian relative error\n{'set':<24}{'model':<12}{heads}")
    for set_name, by_model in sets.items():
        for name, rows in by_model.items():
            cells = "".join(f"{100 * row['mdre']:>7.1f}%" for row in rows)
            print(f"{set_name:<24}{name:<12}{cells}")


def print_stop(sets: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> None:
    """The early-stop table; bytes saved are the estimates at exactly T."""
    heads = f"{'stopped':>9}{'bytes saved':>13}{'stops > 15%':>13}{'MdRE':>8}"
    print(f"\nEarly stopping\n{'set':<24}{'policy':<12}{heads}")
    for set_name, policies in sets.items():
        for name, m in policies.items():
            print(
                f"{set_name:<24}{name:<12}{m['stopped']:>9.1%}"
                f"{m['bytes_saved_at_t']:>13.1%}{m['over_15']:>13.1%}{m['mdre']:>8.1%}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the served model.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT,
        help="directory for models/ and web/ (default: the repo root)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="also train and score ridge, the MLP and the GRU (about 8 minutes); "
        "without it their scores are kept from the existing results.json",
    )
    args = parser.parse_args()
    start = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - start:5.1f} s] {message}", flush=True)

    sets = evaluation.split(data.load_tests())
    snaps_by_id = data.snapshots_by_test(data.load_snapshots())
    train_tables = tables_by_t(sets["train"], snaps_by_id)
    val_tables = tables_by_t(sets["validation"], snaps_by_id)
    log("built train and validation features")
    trained = fit(sets["train"], train_tables, val_tables)
    spec = trained.spec
    log(f"trained XGBoost: {trained.n_trees} trees")

    onnx_bytes = export_onnx(trained)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    gap = parity_gap(trained, session, stacked(val_tables, spec)[0])
    if gap > PARITY_TOLERANCE:
        raise RuntimeError(f"ONNX differs from XGBoost by {gap:.2g} in log(Mbps)")
    version = model_version(datetime.now(UTC), onnx_bytes)
    log(f"exported {version}: at most {gap:.1e} from XGBoost in log(Mbps)")

    served = served_predictor(session, spec)
    stop = fit_stop(trained, sets["train"], train_tables, val_tables)
    stop_bytes = export_stop_onnx(stop)
    stop_session = ort.InferenceSession(stop_bytes, providers=["CPUExecutionProvider"])
    gap = stop_parity_gap(stop, stop_session, stacked(val_tables, spec)[0])
    if gap > PARITY_TOLERANCE:
        raise RuntimeError(f"stop.onnx differs from XGBoost by {gap:.2g}")
    n_stop_trees = int(stop.best_iteration) + 1
    log(f"trained the early-stop classifier: {n_stop_trees} trees, ONNX gap {gap:.1e}")

    def stop_inputs_of(name: str, t: Tables) -> StopInputs:
        return stop_inputs(
            t,
            sets[name],
            snaps_by_id,
            served,
            lambda table: predict_stop_onnx(stop_session, design(table, spec)),
        )

    gap = check_stop_validation(stop_policies(stop_inputs_of("validation", val_tables)))
    log(f"early-stop validation figures: within {100 * gap:.2f} points of the notebook")

    predictors = {SERVED: served, **BASELINES}
    other_info: dict[str, dict[str, Any]] = {}
    if args.all_models:
        others, other_info = fit_other_models(train_tables, val_tables, spec)
        predictors |= others
        log("trained ridge, the MLP and the GRU")

    # Every model is fixed from here on; nothing below feeds back into a choice.
    tables = {"validation": val_tables} | {
        name: tables_by_t(sets[name], snaps_by_id)
        for name in ("test", "asn_holdout", "asn_holdout_ex_largest")
    }
    reports = {name: score(t, predictors) for name, t in tables.items()}
    if not args.all_models:
        other_info = keep_other_models(read_previous(args.out), reports, spec)
    stop_x = {name: stop_inputs_of(name, t) for name, t in tables.items()}
    stop_sets = {name: stop_policies(x) for name, x in stop_x.items()}
    log("scored validation, test and the ASN hold-out")

    results = {
        "model_version": version,
        "expected_error": expected_error(reports["validation"][SERVED]),
        "model": {
            "name": "XGBoost",
            "params": XGB_PARAMS,
            "n_trees": trained.n_trees,
            "n_train_rows": spec["n_train_rows"],
        },
        "other_models": other_info,
        "trained_on": {
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
        },
        "asn_holdout": asdict(evaluation.holdout_summary(sets["asn_holdout"])),
        "sets": reports,
        "test_breakdowns": breakdowns(
            tables["test"],
            {name: predictors[name] for name in (SERVED, "baseline_a")},
            top_countries(sets["test"]),
        ),
        "bytes_sent": {
            name: bytes_by_t(t, sets[name], snaps_by_id) for name, t in tables.items()
        },
        "early_stop": {
            "model": {
                "name": "XGBoost classifier",
                "params": STOP_PARAMS,
                "n_trees": n_stop_trees,
                "crossfit_folds": CROSSFIT_FOLDS,
            },
            "sets": stop_sets,
            "test_by_throughput_mbps": {
                "threshold": STOP_THRESHOLDS[0],
                "groups": stop_by_throughput(stop_x["test"], STOP_THRESHOLDS[0]),
            },
        },
    }
    paths = write_outputs(args.out, onnx_bytes, stop_bytes, spec, results)
    print_results(reports)
    print_stop(stop_sets)
    print()
    log("wrote " + ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
