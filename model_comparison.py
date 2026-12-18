#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Leakage-safe interval contracts and five-arm comparison utilities.

The orchestration primitives here are deliberately independent of the costly
voxel trainer.  A caller supplies fold-local prior builders; this module owns
stable row identity, composite-hole splits, paired metrics and promotion rules.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Callable, Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


COMPARISON_SCHEMA_VERSION = 1
MODEL_ARMS = (
    "gnnwr_baseline",
    "paper_2d_gnnwr",
    "wpca_3d_extension_gnnwr",
    "voxel_3d_gnnwr",
    "paper_2d_voxel_3d_gnnwr",
)


def _safe_json(value):
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_safe_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe_json(value.tolist())
    if isinstance(value, np.generic):
        return _safe_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def stable_hash(value):
    payload = json.dumps(_safe_json(value), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_interval_row_id(frame, area_col="mining_area", hole_col="hole_id"):
    """Return row-order-independent IDs from immutable interval identity."""
    depth_from = pd.to_numeric(frame.get("depth_from"), errors="coerce")
    depth_to = pd.to_numeric(frame.get("depth_to"), errors="coerce")
    area = frame.get(area_col, pd.Series([None] * len(frame), index=frame.index))
    hole = frame[hole_col].astype(str).str.strip().str.casefold()
    ids = []
    for a, h, top, bottom in zip(area, hole, depth_from, depth_to):
        ids.append(stable_hash({"area": None if pd.isna(a) else str(a), "hole": h,
                                "depth_from": None if pd.isna(top) else float(top),
                                "depth_to": None if pd.isna(bottom) else float(bottom)})[:24])
    if len(set(ids)) != len(ids):
        # Identical source intervals remain distinguishable without relying on
        # a post-concat DataFrame index.
        counts = {}
        unique = []
        for value in ids:
            occurrence = counts.get(value, 0)
            counts[value] = occurrence + 1
            unique.append(f"{value}-{occurrence}")
        ids = unique
    return pd.Series(ids, index=frame.index, dtype="object")


@dataclass(frozen=True)
class IntervalContract:
    frame: pd.DataFrame
    row_id_col: str = "row_id"
    area_col: str = "mining_area"
    hole_col: str = "hole_id"
    target_col: str = "target"
    z_col: str = "z_center_absolute"

    def __post_init__(self):
        required = {self.row_id_col, self.hole_col, self.target_col, "x", "y", self.z_col}
        missing = sorted(required - set(self.frame.columns))
        if missing:
            raise ValueError(f"interval contract missing columns: {missing}")
        if self.frame[self.row_id_col].isna().any() or self.frame[self.row_id_col].duplicated().any():
            raise ValueError("row_id must be non-null and unique")

    @property
    def group_keys(self):
        if self.area_col in self.frame.columns:
            return pd.Series(list(zip(self.frame[self.area_col],
                                      self.frame[self.hole_col].astype(str).str.strip().str.casefold())),
                             index=self.frame.index, dtype="object")
        return self.frame[self.hole_col].astype(str).str.strip().str.casefold()

    @property
    def fingerprint(self):
        columns = [self.row_id_col, self.target_col, "x", "y", self.z_col]
        payload = self.frame[columns].sort_values(self.row_id_col).to_dict("records")
        return stable_hash({"schema": COMPARISON_SCHEMA_VERSION, "rows": payload})


def build_interval_contract(frame, target_col="target"):
    data = frame.copy()
    if "row_id" not in data.columns:
        data["row_id"] = make_interval_row_id(data)
    if "z_center_absolute" not in data.columns:
        if "elevation" not in data.columns:
            raise ValueError("z_center_absolute or elevation is required")
        data["z_center_absolute"] = (
            pd.to_numeric(data["elevation"], errors="coerce") -
            (pd.to_numeric(data["depth_from"], errors="coerce") +
             pd.to_numeric(data["depth_to"], errors="coerce")) / 2.0)
    return IntervalContract(data, target_col=target_col)


class BalancedCompositeHoleKFold:
    """Deterministic group folds balanced by interval labels and mining area."""

    def __init__(self, n_splits=5, seed=42):
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")

    def split(self, contract: IntervalContract):
        frame = contract.frame
        keys = contract.group_keys
        stats = pd.DataFrame({"group": keys, "target": frame[contract.target_col].astype(float)})
        if contract.area_col in frame.columns:
            stats["area"] = frame[contract.area_col].values
        else:
            stats["area"] = "__ALL__"
        grouped = stats.groupby("group", sort=False).agg(
            positives=("target", "sum"), total=("target", "size"), area=("area", "first"))
        if len(grouped) < self.n_splits:
            raise ValueError(f"{len(grouped)} groups cannot support {self.n_splits} folds")
        grouped["negatives"] = grouped["total"] - grouped["positives"]
        rng = np.random.RandomState(self.seed)
        grouped["tie"] = rng.uniform(size=len(grouped))
        grouped = grouped.sort_values(["total", "positives", "tie"], ascending=False)

        totals = np.zeros((self.n_splits, 3), dtype=float)
        area_counts = [dict() for _ in range(self.n_splits)]
        assignments = [[] for _ in range(self.n_splits)]
        target_total = grouped[["positives", "negatives", "total"]].sum().to_numpy(float)
        for key, row in grouped.iterrows():
            vector = row[["positives", "negatives", "total"]].to_numpy(float)
            scores = []
            for fold in range(self.n_splits):
                candidate = totals.copy(); candidate[fold] += vector
                imbalance = np.square((candidate - target_total / self.n_splits) /
                                      np.maximum(target_total, 1.0)).sum()
                area_penalty = area_counts[fold].get(row["area"], 0) * 1e-3
                scores.append(imbalance + area_penalty)
            chosen = int(np.argmin(scores))
            totals[chosen] += vector
            area_counts[chosen][row["area"]] = area_counts[chosen].get(row["area"], 0) + 1
            assignments[chosen].append(key)

        for fold, test_groups in enumerate(assignments):
            test_mask = keys.isin(set(test_groups)).to_numpy()
            yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask), {
                "fold": fold, "train_groups": set(keys[~test_mask]),
                "test_groups": set(keys[test_mask])}


def validate_oof_predictions(contract: IntervalContract, predictions: pd.DataFrame,
                             prior_kind=None):
    required = {"row_id", "prior_probability", "prior_available",
                "fit_group_hash", "query_group"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"OOF predictions missing columns: {missing}")
    if predictions["row_id"].duplicated().any():
        raise ValueError("OOF predictions contain duplicate row_id")
    expected = set(contract.frame[contract.row_id_col])
    actual = set(predictions["row_id"])
    if expected != actual:
        raise ValueError(f"OOF row coverage mismatch: missing={len(expected-actual)} extra={len(actual-expected)}")
    available = predictions["prior_available"].astype(bool)
    probs = pd.to_numeric(predictions.loc[available, "prior_probability"], errors="coerce")
    if probs.isna().any() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("available prior probabilities must be finite and in [0,1]")
    if prior_kind is not None and "prior_kind" in predictions.columns:
        if set(predictions["prior_kind"]) != {prior_kind}:
            raise ValueError("prior kind does not match expected artifact")
    return predictions.set_index("row_id").loc[contract.frame[contract.row_id_col]].reset_index()


def interval_metrics(y_true, probability):
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probability, dtype=float).reshape(-1)
    valid = np.isfinite(p)
    y, p = y[valid], p[valid]
    if len(np.unique(y)) != 2:
        return {"interval_pr_auc_ap": np.nan, "brier": np.nan,
                "roc_auc": np.nan, "valid": False, "n": int(len(y))}
    return {"interval_pr_auc_ap": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "valid": True, "n": int(len(y))}


def paired_cluster_bootstrap(frame, prediction_columns, *, target_col="target",
                             area_col="mining_area", hole_col="hole_id",
                             n_bootstrap=2000, seed=42):
    """Paired bootstrap that keeps all intervals from a sampled hole together."""
    data = frame.copy()
    data["_group"] = list(zip(data[area_col], data[hole_col].astype(str).str.casefold()))
    groups = list(dict.fromkeys(data["_group"]))
    rng = np.random.RandomState(seed)
    rows = []
    invalid = 0
    grouped = {key: data[data["_group"] == key] for key in groups}
    for iteration in range(int(n_bootstrap)):
        selected = rng.choice(len(groups), size=len(groups), replace=True)
        sample = pd.concat([grouped[groups[i]] for i in selected], ignore_index=True)
        if sample[target_col].nunique() != 2:
            invalid += 1
            continue
        row = {"iteration": iteration}
        for column in prediction_columns:
            metrics = interval_metrics(sample[target_col], sample[column])
            row[f"{column}__ap"] = metrics["interval_pr_auc_ap"]
            row[f"{column}__brier"] = metrics["brier"]
        rows.append(row)
    return pd.DataFrame(rows), {"requested": int(n_bootstrap),
                                "valid": len(rows), "invalid_single_class": invalid}


def select_default_arm(summary: Mapping[str, Mapping[str, float]],
                       fold_metrics: pd.DataFrame, *, promotion_enabled=True,
                       relative_gain=0.02, brier_tolerance=1e-12):
    """Apply the pre-registered dual-branch promotion rule."""
    single_arms = ["paper_2d_gnnwr", "wpca_3d_extension_gnnwr", "voxel_3d_gnnwr"]
    available = [arm for arm in single_arms if arm in summary and
                 np.isfinite(summary[arm].get("interval_pr_auc_ap", np.nan))]
    if not available:
        return {"selected": "gnnwr_baseline", "promoted": False,
                "reason": "no_valid_single_prior_arm"}
    best_single = max(available, key=lambda arm: summary[arm]["interval_pr_auc_ap"])
    dual = "paper_2d_voxel_3d_gnnwr"
    if not promotion_enabled or dual not in summary:
        return {"selected": best_single, "promoted": False,
                "reason": "promotion_disabled", "best_single": best_single}
    best_ap = summary[best_single]["interval_pr_auc_ap"]
    dual_ap = summary[dual]["interval_pr_auc_ap"]
    gain = (dual_ap - best_ap) / max(abs(best_ap), 1e-12)
    brier_ok = summary[dual]["brier"] <= summary[best_single]["brier"] + brier_tolerance
    paired = fold_metrics.pivot(index="fold", columns="arm", values="interval_pr_auc_ap")
    fold_wins = int((paired[dual] > paired[best_single]).sum()) if (
        dual in paired and best_single in paired) else 0
    majority = int(np.ceil(len(paired) / 2.0))
    promoted = bool(gain >= relative_gain and brier_ok and fold_wins >= majority)
    return {"selected": dual if promoted else best_single,
            "promoted": promoted, "best_single": best_single,
            "relative_ap_gain": float(gain), "brier_not_worse": bool(brier_ok),
            "fold_wins": fold_wins, "required_fold_wins": majority,
            "reason": "promotion_rule_passed" if promoted else "promotion_rule_failed"}


class NestedOOFComparison:
    """Build fold manifests and invoke caller-supplied fold-local prior builders."""

    def __init__(self, outer_splits=5, inner_splits=4, seed=42,
                 mode="formal", promotion_enabled=None):
        if mode not in {"dry_run", "formal"}:
            raise ValueError("mode must be dry_run or formal")
        self.outer_splits = int(outer_splits)
        self.inner_splits = int(inner_splits)
        self.seed = int(seed)
        self.mode = mode
        self.promotion_enabled = (mode == "formal" if promotion_enabled is None
                                  else bool(promotion_enabled))

    def build_prior_oof(self, contract: IntervalContract, prior_kind: str,
                        builder: Callable[[pd.DataFrame, pd.DataFrame, dict], Mapping]):
        """Invoke a fold-local prior builder and return outer-OOF predictions.

        ``builder(fit_df, query_df, context)`` must fit only from ``fit_df``
        and return probability/availability arrays for ``query_df``. Inner
        calls generate the priors used to train the outer-fold GNNWR; the
        outer call fits all outer-train holes and predicts outer-test holes.
        """
        outputs, inner_outputs = [], []
        splitter = BalancedCompositeHoleKFold(self.outer_splits, self.seed)
        for train_idx, test_idx, outer_context in splitter.split(contract):
            outer_train = build_interval_contract(
                contract.frame.iloc[train_idx].copy(), target_col=contract.target_col)
            test_df = contract.frame.iloc[test_idx].copy()
            outer_fit_groups = set(outer_train.group_keys)
            outer_query_contract = build_interval_contract(test_df.copy(), target_col=contract.target_col)
            outer_query_groups = set(outer_query_contract.group_keys)
            inner_splitter = BalancedCompositeHoleKFold(
                self.inner_splits, self.seed + outer_context['fold'] + 1)
            for inner_train_idx, inner_test_idx, inner_context in inner_splitter.split(outer_train):
                fit_df = outer_train.frame.iloc[inner_train_idx].copy()
                query_df = outer_train.frame.iloc[inner_test_idx].copy()
                context = {'stage': 'inner', 'outer_fold': outer_context['fold'],
                           'inner_fold': inner_context['fold'],
                           'fit_groups': inner_context['train_groups'],
                           'query_groups': inner_context['test_groups'],
                           'seed': self.seed + outer_context['fold'] * 100 + inner_context['fold']}
                prediction = dict(builder(fit_df, query_df, context))
                inner_outputs.append(self._prior_frame(query_df, prediction, prior_kind, context))
            context = {'stage': 'outer', 'outer_fold': outer_context['fold'],
                       'inner_fold': None, 'fit_groups': outer_context['train_groups'],
                       'query_groups': outer_context['test_groups'],
                       'seed': self.seed + outer_context['fold'] * 1000}
            prediction = dict(builder(outer_train.frame.copy(), test_df, context))
            outputs.append(self._prior_frame(test_df, prediction, prior_kind, context))
        outer = pd.concat(outputs, ignore_index=True)
        outer_contract = validate_oof_predictions(contract, outer, prior_kind=prior_kind)
        inner = pd.concat(inner_outputs, ignore_index=True)
        return {'outer_oof': outer_contract, 'inner_oof': inner,
                'prior_kind': prior_kind, 'contract_fingerprint': contract.fingerprint}

    @staticmethod
    def _prior_frame(query_df, prediction, prior_kind, context):
        probability = np.asarray(prediction['prior_probability'], dtype=np.float32).reshape(-1)
        available = np.asarray(prediction.get('prior_available', np.isfinite(probability)),
                               dtype=bool).reshape(-1)
        if len(probability) != len(query_df) or len(available) != len(query_df):
            raise ValueError('prior builder returned wrong row count')
        query_groups = (list(zip(query_df['mining_area'],
                                 query_df['hole_id'].astype(str).str.strip().str.casefold()))
                        if 'mining_area' in query_df.columns
                        else query_df['hole_id'].astype(str).str.strip().str.casefold().tolist())
        fit_groups = set(context['fit_groups'])
        if fit_groups.intersection(query_groups):
            raise ValueError('prior builder context leaks query composite holes')
        fit_hash = stable_hash(sorted(map(str, fit_groups)))
        neutral = np.where(available, probability, 0.5)
        return pd.DataFrame({
            'row_id': query_df['row_id'].to_numpy(),
            'prior_kind': prior_kind,
            'prior_probability': probability,
            'prior_logit': np.log(np.clip(neutral, 1e-6, 1-1e-6) /
                                  np.clip(1-neutral, 1e-6, 1-1e-6)),
            'prior_available': available,
            'fit_group_hash': prediction.get('fit_group_hash', fit_hash),
            'query_group': list(map(str, query_groups)),
            'model_fingerprint': prediction.get('model_fingerprint'),
            'outer_fold': context['outer_fold'],
            'inner_fold': context['inner_fold'],
            'stage': context['stage'],
        })

    def split_manifest(self, contract: IntervalContract):
        manifest = []
        splitter = BalancedCompositeHoleKFold(self.outer_splits, self.seed)
        for train_idx, test_idx, context in splitter.split(contract):
            outer_train = build_interval_contract(contract.frame.iloc[train_idx].copy(),
                                                  target_col=contract.target_col)
            inner = BalancedCompositeHoleKFold(self.inner_splits,
                                               self.seed + context["fold"] + 1)
            inner_rows = []
            for inner_train, inner_test, inner_context in inner.split(outer_train):
                inner_rows.append({"fold": inner_context["fold"],
                                   "train_row_ids": outer_train.frame.iloc[inner_train]["row_id"].tolist(),
                                   "test_row_ids": outer_train.frame.iloc[inner_test]["row_id"].tolist(),
                                   "train_groups": sorted(map(str, inner_context["train_groups"])),
                                   "test_groups": sorted(map(str, inner_context["test_groups"]))})
            manifest.append({"fold": context["fold"],
                             "train_row_ids": contract.frame.iloc[train_idx]["row_id"].tolist(),
                             "test_row_ids": contract.frame.iloc[test_idx]["row_id"].tolist(),
                             "train_groups": sorted(map(str, context["train_groups"])),
                             "test_groups": sorted(map(str, context["test_groups"])),
                             "inner": inner_rows})
        return {"schema_version": COMPARISON_SCHEMA_VERSION,
                "mode": self.mode, "promotion_enabled": self.promotion_enabled,
                "contract_fingerprint": contract.fingerprint, "folds": manifest}
