#!/usr/bin/env python3
"""LPIFM evaluation protocol: main table, appendix A/B, and T-vector export.

Compares LPIFM pairwise predictions and classical objective fusion metrics
against human GT (ternary Acc / F1), with T-BT (and Ti / T-NR / T-NW) ranking
correlations.

κ* is selected once on a calibration GT (default protocol: training /
seen-images × seen-methods), then frozen for all report settings. MAD is
still computed per eval Label scene over that setting's Label methods.
Paper freeze: ``--kappa 0.09``.

Hard GT constraints for eval JSON (fail fast, no silent adaptation):
- no self-pairs (a_path == b_path);
- no bidirectional duplicates (both (A,B) and (B,A));
- every Label scene must include the full undirected pair set C(M,2);
- no cross-scene pairs.

κ* must be provided via ``--kappa`` or ``--kappa-calibrate-gt``; eval-GT oracle
selection requires ``--allow-eval-gt-oracle``.

Calibration GT may be a training JSON with self-pairs and/or both directions;
it is canonicalized (drop self; one undirected record per scene×{A,B}) before
tie-rate matching. Conflicting bidirectional labels are rejected.

Objective metrics: scalar scores are used only to form κ·MAD win/tie/loss
labels; Acc/F1 and all T vectors (T-BT/Ti/T-NR/T-NW) consume those labels only.

Default metrics workbook: ``Objective_Metrics.xlsx`` — one sheet per metric.
Expected sheets (19): VIFB-13 (Cross_entropy, Entropy, Mutinf, Psnr,
Avg_gradient, Edge_intensity, Qabf, Variance, Spatial_frequency, Rmse, Ssim,
Qcb, Qcv) plus VIFF, Nabf, MS-SSIM, SCD, FMI, CC. Extra sheets are included
automatically; ``LOWER_BETTER`` controls orientation (negate when loading).

Metrics may be loaded from the xlsx as-is, or (re)computed from a VIFB-layout
``--images-dir``:
- ``--compute-vifb13`` → all 13 VIFB metrics via ``lpifm.vifb13`` (float64 0–255
  RGB, channel-average; not the grayscale [0,1] EXTRA loader);
- ``--extra-metrics`` → the six EXTRA metrics (VIFF, Nabf, MS-SSIM, SCD, FMI, CC)
  with grayscale [0,1] inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from scipy.ndimage import correlate
from scipy.signal import convolve2d, correlate2d
from scipy.stats import kendalltau, spearmanr
import warnings

from lpifm.vifb13 import (
    VIFB13_METRICS,
    VIFB13_SHEET_NAMES,
    find_image as _find_vifb_image,
    load_vifb_image,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LABEL_A, LABEL_B, LABEL_TIE = 0, 1, 2

# Oriented: larger is better. Lower-better metrics are negated when loaded.
# Keys are matched case-insensitively against Excel sheet names (after
# normalizing '-' / '_' / spaces). Includes VIFB-13 + Objective_Metrics extras.
LOWER_BETTER = {
    "Cross_entropy",
    "CE",
    "Rmse",
    "RMSE",
    "Qcv",
    "Nabf",
    "NABF",
    "N_ABF",
    "NAB/F",
}


def _normalize_metric_key(name: str) -> str:
    """Normalize sheet / alias keys for case- and punctuation-insensitive match."""
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


_LOWER_BETTER_KEYS = {_normalize_metric_key(k) for k in LOWER_BETTER}


def is_lower_better(sheet_name: str) -> bool:
    return _normalize_metric_key(sheet_name) in _LOWER_BETTER_KEYS

DEFAULT_KAPPA_GRID = tuple(
    [round(0.01 * i, 2) for i in range(1, 11)] + [0.15, 0.20, 0.30]
)  # 0.01..0.10, then 0.15, 0.20, 0.30
REL_TIE_ERR_TARGET = 0.10  # |r_tie(κ*)-r_tie_GT| / r_tie_GT


PathLike = Path | str
PairKey = Tuple[str, str]  # (a_path, b_path)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _normalize_pair_path(path: str) -> str:
    """Canonical pair path using forward slashes."""
    return str(path).replace("\\", "/")


def _parse_path(path: str) -> Tuple[str, str]:
    """'Method/scene.jpg' -> (method, scene)."""
    method, fname = _normalize_pair_path(path).split("/", 1)
    scene = Path(fname).stem
    return method, scene


def _directed_semantic_key(a_path: str, b_path: str) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """Identity by (method, scene), independent of separators/extensions."""
    return _parse_path(a_path), _parse_path(b_path)


def _require_ternary_label(value: object, *, where: str) -> int:
    """Accept only exact ternary labels {0,1,2}; reject bool and truncated floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{where} invalid label type={type(value).__name__}: {value!r}")
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(f"{where} non-integer label={value!r}")
    lab = int(value)
    if lab not in (0, 1, 2):
        raise ValueError(f"{where} invalid label={lab}")
    return lab


def _require_aligned_pairs_labels(
    pairs: Sequence[dict], labels: Sequence[int], *, where: str
) -> None:
    if len(pairs) != len(labels):
        raise ValueError(
            f"{where}: pairs length {len(pairs)} != labels length {len(labels)}"
        )


def _validate_kappa(kappa: float, *, where: str = "kappa") -> float:
    value = float(kappa)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{where} must be finite and >= 0, got {kappa!r}")
    return value


def _parse_kappa_grid(raw: str) -> Tuple[float, ...]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("kappa grid must be non-empty")
    grid = [_validate_kappa(float(x), where="kappa-grid value") for x in values]
    if len(set(grid)) != len(grid):
        raise ValueError(f"kappa grid has duplicate values: {grid}")
    return tuple(grid)


def load_gt_json(path: PathLike) -> List[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"GT JSON must be a list: {path}")
    out = []
    for i, row in enumerate(data):
        if "a_path" not in row or "b_path" not in row or "label" not in row:
            raise ValueError(f"GT row {i} missing a_path/b_path/label")
        lab = _require_ternary_label(row["label"], where=f"GT row {i}")
        out.append(
            {
                "a_path": _normalize_pair_path(row["a_path"]),
                "b_path": _normalize_pair_path(row["b_path"]),
                "label": lab,
            }
        )
    return out


def load_pred_json(path: PathLike) -> List[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"LPIFM JSON must be a list: {path}")
    out = []
    for i, row in enumerate(data):
        if "a_path" not in row or "b_path" not in row:
            raise ValueError(f"LPIFM row {i} missing a_path/b_path")
        if "predict_label" in row:
            pred = _require_ternary_label(
                row["predict_label"], where=f"LPIFM row {i} predict_label"
            )
        elif "label" in row:
            pred = _require_ternary_label(row["label"], where=f"LPIFM row {i} label")
        else:
            raise ValueError(f"LPIFM row {i} missing predict_label/label")
        out.append(
            {
                "a_path": _normalize_pair_path(row["a_path"]),
                "b_path": _normalize_pair_path(row["b_path"]),
                "predict_label": pred,
            }
        )
    return out


def align_pred_to_gt(
    gt_rows: Sequence[dict], pred_rows: Sequence[dict]
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Return (y_true, y_pred, aligned meta) in GT order."""
    SemanticKey = Tuple[Tuple[str, str], Tuple[str, str]]
    pred_map: Dict[SemanticKey, int] = {}
    first_row: Dict[SemanticKey, int] = {}
    dup_msgs: List[str] = []
    for i, r in enumerate(pred_rows):
        key = _directed_semantic_key(r["a_path"], r["b_path"])
        if key in first_row:
            dup_msgs.append(
                f"({r['a_path']}, {r['b_path']}) at rows {first_row[key]} and {i}"
            )
            continue
        first_row[key] = i
        pred_map[key] = r["predict_label"]
    if dup_msgs:
        show = "; ".join(dup_msgs[:5])
        more = f" (+{len(dup_msgs) - 5} more)" if len(dup_msgs) > 5 else ""
        raise ValueError(
            f"LPIFM predictions have duplicate pair keys: {show}{more}"
        )

    y_true: List[int] = []
    y_pred: List[int] = []
    meta: List[dict] = []
    missing = 0
    gt_keys: set = set()
    for r in gt_rows:
        key = _directed_semantic_key(r["a_path"], r["b_path"])
        gt_keys.add(key)
        if key not in pred_map:
            missing += 1
            continue
        y_true.append(r["label"])
        y_pred.append(pred_map[key])
        meta.append(r)
    if missing:
        raise ValueError(
            f"LPIFM predictions missing {missing}/{len(gt_rows)} GT pairs"
        )
    surplus = sorted(pred_map.keys() - gt_keys)
    if surplus:
        show = "; ".join(
            f"({a[0]}/{a[1]}, {b[0]}/{b[1]})" for a, b in surplus[:5]
        )
        more = f" (+{len(surplus) - 5} more)" if len(surplus) > 5 else ""
        raise ValueError(
            f"LPIFM predictions have {len(surplus)} keys not in GT: {show}{more}"
        )
    return np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int), meta


def label_universe(gt_rows: Sequence[dict]) -> Tuple[List[str], List[str]]:
    """Methods and scenes appearing in GT labels (sorted)."""
    methods, scenes = set(), set()
    for r in gt_rows:
        for p in (r["a_path"], r["b_path"]):
            m, s = _parse_path(p)
            methods.add(m)
            scenes.add(s)
    return sorted(methods), sorted(scenes)


def _undirected_pair_label(
    a_path: str, b_path: str, label: int
) -> Tuple[Tuple[str, str, str], int]:
    """Map a directed pair to (scene, lo_method, hi_method) with oriented label."""
    m_a, s_a = _parse_path(a_path)
    m_b, s_b = _parse_path(b_path)
    if s_a != s_b:
        raise ValueError(
            f"Cross-scene pair not supported: {a_path} vs {b_path}"
        )
    if m_a == m_b:
        raise ValueError(f"Self method pair not supported: {a_path} vs {b_path}")
    if m_a < m_b:
        return (s_a, m_a, m_b), int(label)
    if label == LABEL_A:
        oriented = LABEL_B
    elif label == LABEL_B:
        oriented = LABEL_A
    else:
        oriented = LABEL_TIE
    return (s_a, m_b, m_a), oriented


def canonicalize_gt_for_kappa_calibration(gt_rows: Sequence[dict]) -> List[dict]:
    """Undirected non-self pairs for κ* tie-rate calibration.

    Training JSONs may include self-pairs (``allowself``) and/or both (A,B)
    and (B,A). Objective ``r_tie(κ)`` enumerates unordered method pairs only,
    so GT ``r_tie`` must use the same support: drop self-pairs and keep one
    record per unordered {A,B} on a scene. Conflicting labels after direction
    normalization are rejected.
    """
    best: Dict[Tuple[str, str, str], dict] = {}
    for r in gt_rows:
        a_path, b_path = r["a_path"], r["b_path"]
        if a_path == b_path:
            continue
        m_a, s_a = _parse_path(a_path)
        m_b, s_b = _parse_path(b_path)
        if s_a != s_b:
            raise ValueError(
                f"Calibration GT cross-scene pair not supported: "
                f"{a_path} vs {b_path}"
            )
        if m_a == m_b:
            continue
        key, oriented = _undirected_pair_label(a_path, b_path, int(r["label"]))
        if key in best:
            prev = int(best[key]["label"])
            if prev != oriented:
                raise ValueError(
                    f"Calibration GT conflicting labels for scene={key[0]} "
                    f"methods={{{key[1]}, {key[2]}}}: {prev} vs {oriented}"
                )
            continue
        if m_a < m_b:
            store_a, store_b = a_path, b_path
        else:
            store_a, store_b = b_path, a_path
        best[key] = {
            "a_path": store_a,
            "b_path": store_b,
            "label": oriented,
        }
    if not best:
        raise ValueError("Calibration GT has no non-self method pairs")
    return list(best.values())


def validate_label_pairs(gt_rows: Sequence[dict], *, source: str = "GT") -> None:
    """Fail fast on self-pairs, bidirectional pairs, or incomplete pair graphs.

    Expected Label shape: undirected method pairs only (one directed record per
    unordered {A,B} on a scene), same-scene endpoints, and the full C(M,2)
    pair set on every Label scene.
    """
    if not gt_rows:
        raise ValueError(f"{source} JSON is empty")

    seen: Dict[Tuple[Tuple[str, str], Tuple[str, str]], int] = {}
    reverse_hits: List[str] = []
    self_hits: List[str] = []
    cross_scene: List[str] = []
    scene_pairs: Dict[str, set] = defaultdict(set)

    for i, r in enumerate(gt_rows):
        a_path, b_path = r["a_path"], r["b_path"]
        m_a, s_a = _parse_path(a_path)
        m_b, s_b = _parse_path(b_path)
        if (m_a, s_a) == (m_b, s_b):
            self_hits.append(f"row {i}: {a_path}")
            continue
        key = ((m_a, s_a), (m_b, s_b))
        if key in seen:
            raise ValueError(
                f"{source} duplicate pair at rows {seen[key]} and {i}: "
                f"({a_path}, {b_path})"
            )
        rev = ((m_b, s_b), (m_a, s_a))
        if rev in seen:
            reverse_hits.append(
                f"rows {seen[rev]} & {i}: ({a_path}, {b_path}) and reverse"
            )
        seen[key] = i

        if s_a != s_b:
            cross_scene.append(f"row {i}: {a_path} vs {b_path}")
            continue
        lo, hi = (m_a, m_b) if m_a < m_b else (m_b, m_a)
        if lo == hi:
            self_hits.append(f"row {i}: same method {m_a} on {s_a}")
            continue
        scene_pairs[s_a].add((lo, hi))

    errors: List[str] = []
    if self_hits:
        show = "; ".join(self_hits[:5])
        more = f" (+{len(self_hits) - 5} more)" if len(self_hits) > 5 else ""
        errors.append(f"self-pairs forbidden: {show}{more}")
    if reverse_hits:
        show = "; ".join(reverse_hits[:5])
        more = f" (+{len(reverse_hits) - 5} more)" if len(reverse_hits) > 5 else ""
        errors.append(f"bidirectional pairs forbidden: {show}{more}")
    if cross_scene:
        show = "; ".join(cross_scene[:5])
        more = f" (+{len(cross_scene) - 5} more)" if len(cross_scene) > 5 else ""
        errors.append(f"cross-scene pairs forbidden: {show}{more}")

    methods, scenes = label_universe(gt_rows)
    expected = {
        (methods[i], methods[j])
        for i in range(len(methods))
        for j in range(i + 1, len(methods))
    }
    incomplete: List[str] = []
    for scene in scenes:
        present = scene_pairs.get(scene, set())
        missing = sorted(expected - present)
        if missing:
            show_m = ", ".join(f"{{{a}, {b}}}" for a, b in missing[:5])
            more_m = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            incomplete.append(f"{scene} missing pairs {show_m}{more_m}")
    if incomplete:
        show = "; ".join(incomplete[:5])
        more = f" (+{len(incomplete) - 5} more)" if len(incomplete) > 5 else ""
        errors.append(
            f"every Label scene must include all C(M,2) method pairs: {show}{more}"
        )

    if errors:
        raise ValueError(f"{source} Label validation failed:\n- " + "\n- ".join(errors))


def load_metrics_xlsx(
    path: PathLike,
    methods: Sequence[str],
    scenes: Sequence[str],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """sheet -> scene -> method -> oriented score (larger better)."""
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    method_set = set(methods)
    scene_set = set(scenes)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    seen_metric_keys: Dict[str, str] = {}

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = list(rows[0])
        if not header or header[0] is None:
            continue
        metric_key = _normalize_metric_key(sheet_name)
        if metric_key in seen_metric_keys:
            raise ValueError(
                f"Duplicate metric sheets after normalization: "
                f"'{seen_metric_keys[metric_key]}' and '{sheet_name}'"
            )
        seen_metric_keys[metric_key] = sheet_name
        col_methods = [str(h) if h is not None else "" for h in header[1:]]
        col_idx: Dict[str, int] = {}
        for i, m in enumerate(col_methods):
            if not m or m not in method_set:
                continue
            if m in col_idx:
                raise ValueError(
                    f"Sheet '{sheet_name}' has duplicate method column '{m}'"
                )
            col_idx[m] = i
        missing_m = [m for m in methods if m not in col_idx]
        if missing_m:
            raise ValueError(
                f"Sheet '{sheet_name}' missing methods used in Label: {missing_m}"
            )

        negate = is_lower_better(sheet_name)
        scene_scores: Dict[str, Dict[str, float]] = {}
        found_scenes = set()
        for row in rows[1:]:
            if not row or row[0] is None:
                continue
            scene = str(row[0])
            if scene not in scene_set:
                continue
            if scene in found_scenes:
                raise ValueError(
                    f"Sheet '{sheet_name}' has duplicate scene row '{scene}'"
                )
            found_scenes.add(scene)
            scores: Dict[str, float] = {}
            for m, i in col_idx.items():
                val = row[i + 1]
                if isinstance(val, bool) or val is None:
                    raise ValueError(
                        f"Missing/invalid score: sheet={sheet_name} "
                        f"scene={scene} method={m} value={val!r}"
                    )
                if isinstance(val, float) and math.isnan(val):
                    raise ValueError(
                        f"Missing score: sheet={sheet_name} scene={scene} method={m}"
                    )
                s = float(val)
                if not math.isfinite(s):
                    raise ValueError(
                        f"Non-finite score: sheet={sheet_name} "
                        f"scene={scene} method={m} value={val!r}"
                    )
                scores[m] = -s if negate else s
            scene_scores[scene] = scores

        missing_s = [s for s in scenes if s not in found_scenes]
        if missing_s:
            raise ValueError(
                f"Sheet '{sheet_name}' missing scenes used in Label: {missing_s}"
            )
        out[sheet_name] = scene_scores

    wb.close()
    if not out:
        raise ValueError(f"No metric sheets found in {path}")
    return out


# ---------------------------------------------------------------------------
# Pairwise from objective scores (κ · MAD)
# ---------------------------------------------------------------------------


def mad_of_pairwise_abs_diffs(scores: Mapping[str, float]) -> float:
    vals = list(scores.values())
    n = len(vals)
    if n < 2:
        return 0.0
    diffs = [abs(vals[i] - vals[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.median(diffs)) if diffs else 0.0


def score_pair_label(s_a: float, s_b: float, tau: float) -> int:
    delta = s_a - s_b
    if abs(delta) <= tau:
        return LABEL_TIE
    return LABEL_A if delta > tau else LABEL_B


def metric_predictions_for_pairs(
    metric_scores: Mapping[str, Mapping[str, float]],
    pairs: Sequence[dict],
    kappa: float,
    methods: Sequence[str],
) -> np.ndarray:
    """Predict ŷ for each GT pair from one metric sheet under fixed κ."""
    kappa = _validate_kappa(kappa)
    method_set = set(methods)
    mad_cache: Dict[str, float] = {}
    preds: List[int] = []
    for r in pairs:
        m_a, scene_a = _parse_path(r["a_path"])
        m_b, scene_b = _parse_path(r["b_path"])
        if scene_a != scene_b:
            raise ValueError(f"Cross-scene pair not supported: {r}")
        if m_a not in method_set or m_b not in method_set:
            raise ValueError(f"Pair methods outside Label universe: {r}")
        scene = scene_a
        if scene not in mad_cache:
            # MAD only over Label methods on this scene.
            scores = {m: metric_scores[scene][m] for m in methods}
            mad_cache[scene] = mad_of_pairwise_abs_diffs(scores)
        mad = mad_cache[scene]
        tau = kappa * mad
        s_a = metric_scores[scene][m_a]
        s_b = metric_scores[scene][m_b]
        preds.append(score_pair_label(s_a, s_b, tau))
    return np.asarray(preds, dtype=int)


def objective_tie_rate(
    all_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    methods: Sequence[str],
    scenes: Sequence[str],
    kappa: float,
) -> float:
    """r_tie(κ) over all sheets × Label scenes × Label method pairs."""
    kappa = _validate_kappa(kappa)
    n_tie = 0
    n_all = 0
    method_list = list(methods)
    for _name, scene_map in all_metrics.items():
        for scene in scenes:
            scores = {m: scene_map[scene][m] for m in method_list}
            mad = mad_of_pairwise_abs_diffs(scores)
            tau = kappa * mad
            for i in range(len(method_list)):
                for j in range(i + 1, len(method_list)):
                    n_all += 1
                    lab = score_pair_label(
                        scores[method_list[i]], scores[method_list[j]], tau
                    )
                    if lab == LABEL_TIE:
                        n_tie += 1
    return n_tie / n_all if n_all else 0.0


def select_kappa_star(
    all_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    methods: Sequence[str],
    scenes: Sequence[str],
    r_tie_gt: float,
    kappa_grid: Sequence[float] = DEFAULT_KAPPA_GRID,
) -> Tuple[float, Dict[float, float]]:
    """κ* = argmin |r_tie(κ)-r_tie_GT|; ties → smaller κ."""
    if not kappa_grid:
        raise ValueError("kappa_grid must be non-empty")
    grid = [_validate_kappa(float(k), where="kappa-grid value") for k in kappa_grid]
    if len(set(grid)) != len(grid):
        raise ValueError(f"kappa grid has duplicate values: {grid}")
    rates: Dict[float, float] = {}
    best_k = float(sorted(grid)[0])
    best_diff = float("inf")
    for k in sorted(grid):
        r = objective_tie_rate(all_metrics, methods, scenes, k)
        rates[k] = r
        diff = abs(r - r_tie_gt)
        if diff < best_diff - 1e-15 or (
            abs(diff - best_diff) <= 1e-15 and k < best_k
        ):
            best_diff = diff
            best_k = float(k)
    return best_k, rates


def calibrate_kappa_from_gt(
    metrics_xlsx: PathLike,
    calibrate_gt_path: PathLike,
    kappa_grid: Sequence[float] = DEFAULT_KAPPA_GRID,
) -> Tuple[float, Dict[float, float], float, List[str], List[str]]:
    """Select κ* on a calibration GT (typically train / seen×seen).

    Returns
    -------
    kappa_star, kappa_rates, r_tie_gt_calibrate, methods, scenes
    """
    raw = load_gt_json(calibrate_gt_path)
    pairs = canonicalize_gt_for_kappa_calibration(raw)
    validate_label_pairs(pairs, source="Calibration GT")
    methods, scenes = label_universe(pairs)
    all_metrics = load_metrics_xlsx(metrics_xlsx, methods, scenes)
    y = np.asarray([r["label"] for r in pairs], dtype=int)
    r_tie_gt = float(np.mean(y == LABEL_TIE))
    kappa_star, kappa_rates = select_kappa_star(
        all_metrics, methods, scenes, r_tie_gt, kappa_grid
    )
    return kappa_star, kappa_rates, r_tie_gt, methods, scenes


def kappa_tie_relative_error(r_tie: float, r_tie_gt: float) -> float:
    """|r - r_GT| / r_GT; if r_GT==0, return 0 when r==0 else +inf."""
    if r_tie_gt > 0:
        return abs(r_tie - r_tie_gt) / r_tie_gt
    return 0.0 if abs(r_tie) <= 1e-15 else float("inf")


def kappa_calibration_warning(
    kappa_star: float,
    r_tie_star: float,
    r_tie_gt: float,
    rel_err: float,
    target: float = REL_TIE_ERR_TARGET,
) -> Optional[str]:
    if rel_err <= target + 1e-15:
        return None
    rel_pct = "inf" if math.isinf(rel_err) else f"{100.0 * rel_err:.2f}%"
    return (
        f"kappa*={kappa_star:g} tie-rate relative error {rel_pct} exceeds "
        f"target {100.0 * target:.0f}% "
        f"(r_tie(kappa*)={r_tie_star:.6f}, r_tie_GT={r_tie_gt:.6f}). "
        f"Consider a denser --kappa-grid."
    )


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"accuracy: y_true shape {yt.shape} != y_pred shape {yp.shape}"
        )
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(yt == yp))


def f1_per_class(y_true: np.ndarray, y_pred: np.ndarray, c: int) -> float:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"f1_per_class: y_true shape {yt.shape} != y_pred shape {yp.shape}"
        )
    tp = int(np.sum((yt == c) & (yp == c)))
    fp = int(np.sum((yt != c) & (yp == c)))
    fn = int(np.sum((yt == c) & (yp != c)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def classification_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"classification_scores: y_true shape {yt.shape} != y_pred shape {yp.shape}"
        )
    f1_a = f1_per_class(yt, yp, LABEL_A)
    f1_b = f1_per_class(yt, yp, LABEL_B)
    f1_t = f1_per_class(yt, yp, LABEL_TIE)
    return {
        "Acc": accuracy(yt, yp),
        "F1_A": f1_a,
        "F1_B": f1_b,
        "F1_Tie": f1_t,
        "macro-F1": (f1_a + f1_b + f1_t) / 3.0,
    }


# ---------------------------------------------------------------------------
# Tournament aggregations: T-BT / Ti / T-NR / T-NW
# ---------------------------------------------------------------------------


def build_win_matrix(
    pairs: Sequence[dict],
    labels: Sequence[int],
    methods: Sequence[str],
) -> np.ndarray:
    """W[j,k] = wins of j over k; ties add 0.5 to both directions."""
    _require_aligned_pairs_labels(pairs, labels, where="build_win_matrix")
    idx = {m: i for i, m in enumerate(methods)}
    m = len(methods)
    W = np.zeros((m, m), dtype=float)
    for r, lab in zip(pairs, labels):
        ja, _ = _parse_path(r["a_path"])
        jb, _ = _parse_path(r["b_path"])
        if ja not in idx or jb not in idx:
            continue
        i, j = idx[ja], idx[jb]
        if i == j:
            continue
        if lab == LABEL_A:
            W[i, j] += 1.0
        elif lab == LABEL_B:
            W[j, i] += 1.0
        else:
            W[i, j] += 0.5
            W[j, i] += 0.5
    return W


def fit_bradley_terry(
    W: np.ndarray,
    max_iter: int = 20000,
    tol: float = 1e-10,
    eps: float = 1e-12,
) -> np.ndarray:
    """Hunter MM for BT with half-win ties already folded into W. Returns π, sum=1."""
    m = W.shape[0]
    if m == 0:
        return np.asarray([])
    n = W + W.T  # total comparisons between each pair
    wins = W.sum(axis=1)
    pi = np.ones(m, dtype=float) / m
    converged = False
    last_delta = float("inf")
    for _ in range(max_iter):
        pi_new = np.zeros(m, dtype=float)
        for j in range(m):
            denom = 0.0
            for k in range(m):
                if j == k or n[j, k] == 0:
                    continue
                denom += n[j, k] / (pi[j] + pi[k])
            if denom > 0 and wins[j] > 0:
                pi_new[j] = wins[j] / denom
            elif denom > 0:
                pi_new[j] = eps
            else:
                pi_new[j] = pi[j]
        pi_new = np.maximum(pi_new, eps)
        s = pi_new.sum()
        if s <= 0:
            pi_new = np.ones(m) / m
        else:
            pi_new /= s
        last_delta = float(np.max(np.abs(pi_new - pi)))
        if last_delta < tol:
            pi = pi_new
            converged = True
            break
        pi = pi_new
    if not converged:
        warnings.warn(
            f"Bradley-Terry MM did not converge within {max_iter} iterations "
            f"(max |Δπ|={last_delta:.3e}, tol={tol:.3e}); returning last iterate.",
            RuntimeWarning,
            stacklevel=2,
        )
    return pi


def t_bt_vector(
    pairs: Sequence[dict], labels: Sequence[int], methods: Sequence[str]
) -> Dict[str, float]:
    W = build_win_matrix(pairs, labels, methods)
    pi = fit_bradley_terry(W)
    return {m: float(pi[i]) for i, m in enumerate(methods)}


def t_nr_tnw_vectors(
    pairs: Sequence[dict], labels: Sequence[int], methods: Sequence[str]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    _require_aligned_pairs_labels(pairs, labels, where="t_nr_tnw_vectors")
    idx = {m: i for i, m in enumerate(methods)}
    points = np.zeros(len(methods), dtype=float)
    games = np.zeros(len(methods), dtype=float)
    for r, lab in zip(pairs, labels):
        ja, _ = _parse_path(r["a_path"])
        jb, _ = _parse_path(r["b_path"])
        if ja not in idx or jb not in idx or ja == jb:
            continue
        i, j = idx[ja], idx[jb]
        if lab == LABEL_A:
            ua, ub = 1.0, 0.0
        elif lab == LABEL_B:
            ua, ub = 0.0, 1.0
        else:
            ua, ub = 0.5, 0.5
        points[i] += ua
        points[j] += ub
        games[i] += 1.0
        games[j] += 1.0
    t_nr = {
        m: (float(points[i] / games[i]) if games[i] > 0 else 0.0)
        for i, m in enumerate(methods)
    }
    total = float(points.sum())
    if total <= 0:
        t_nw = {m: 0.0 for m in methods}
    else:
        t_nw = {m: float(points[i] / total) for i, m in enumerate(methods)}
    return t_nr, t_nw


def t_i_vector_from_pairwise(
    pairs: Sequence[dict], labels: Sequence[int], methods: Sequence[str]
) -> Dict[str, float]:
    """Per-scene co-winner share from pairwise points, then average over scenes."""
    _require_aligned_pairs_labels(pairs, labels, where="t_i_vector_from_pairwise")
    # scene -> method -> points
    scene_pts: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    scene_methods: Dict[str, set] = defaultdict(set)
    for r, lab in zip(pairs, labels):
        ja, sa = _parse_path(r["a_path"])
        jb, sb = _parse_path(r["b_path"])
        if sa != sb or ja == jb:
            continue
        scene_methods[sa].add(ja)
        scene_methods[sa].add(jb)
        if lab == LABEL_A:
            scene_pts[sa][ja] += 1.0
            scene_pts[sa][jb] += 0.0
        elif lab == LABEL_B:
            scene_pts[sa][jb] += 1.0
            scene_pts[sa][ja] += 0.0
        else:
            scene_pts[sa][ja] += 0.5
            scene_pts[sa][jb] += 0.5

    share = {m: 0.0 for m in methods}
    scenes = sorted(scene_pts.keys())
    if not scenes:
        return share
    for scene in scenes:
        pts = scene_pts[scene]
        # Only methods that appear on this scene.
        present = [m for m in methods if m in scene_methods[scene]]
        if not present:
            continue
        vals = [pts.get(m, 0.0) for m in present]
        best = max(vals)
        winners = [m for m in present if pts.get(m, 0.0) >= best - 1e-15]
        frac = 1.0 / len(winners)
        for m in winners:
            share[m] += frac
    n = float(len(scenes))
    return {m: share[m] / n for m in methods}


def all_t_vectors_from_pairwise(
    pairs: Sequence[dict], labels: Sequence[int], methods: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    t_nr, t_nw = t_nr_tnw_vectors(pairs, labels, methods)
    return {
        "T-BT": t_bt_vector(pairs, labels, methods),
        "Ti": t_i_vector_from_pairwise(pairs, labels, methods),
        "T-NR": t_nr,
        "T-NW": t_nw,
    }


def all_t_vectors_from_metric(
    metric_scores: Mapping[str, Mapping[str, float]],
    pairs: Sequence[dict],
    methods: Sequence[str],
    kappa: float,
) -> Dict[str, Dict[str, float]]:
    """Objective scores → κ·MAD ternary labels → same T aggregations as GT/LPIFM.

    Raw scalar scores are never fed into T-BT / Ti / T-NR / T-NW.
    """
    preds = metric_predictions_for_pairs(metric_scores, pairs, kappa, methods)
    return all_t_vectors_from_pairwise(pairs, preds.tolist(), methods)


def rank_corr(
    pred: Mapping[str, float], gt: Mapping[str, float], methods: Sequence[str]
) -> Tuple[float, float]:
    x = np.asarray([pred[m] for m in methods], dtype=float)
    y = np.asarray([gt[m] for m in methods], dtype=float)
    if len(methods) < 2:
        return float("nan"), float("nan")
    rho = spearmanr(x, y).correlation
    tau = kendalltau(x, y, variant="b").correlation
    rho = float(rho) if rho is not None and not (isinstance(rho, float) and math.isnan(rho)) else float("nan")
    tau = float(tau) if tau is not None and not (isinstance(tau, float) and math.isnan(tau)) else float("nan")
    return rho, tau


# ---------------------------------------------------------------------------
# Evaluation orchestration
# ---------------------------------------------------------------------------


@dataclass
class EvalBundle:
    methods: List[str]
    scenes: List[str]
    pairs: List[dict]
    y_gt: np.ndarray
    y_lpifm: np.ndarray
    metric_names: List[str]
    kappa_star: float
    kappa_source: str  # calibrate_gt | fixed | eval_gt_oracle
    r_tie_gt: float  # eval-setting GT tie rate (informational)
    r_tie_gt_calibrate: float  # GT tie rate used to pick κ*
    kappa_rates: Dict[float, float]  # objective rates on calibration universe
    kappa_rel_err: float
    kappa_rel_err_ok: bool
    kappa_warning: Optional[str]
    kappa_calibrate_methods: List[str]
    kappa_calibrate_scenes: List[str]
    t_gt: Dict[str, Dict[str, float]]
    t_lpifm: Dict[str, Dict[str, float]]
    t_metrics: Dict[str, Dict[str, Dict[str, float]]]  # metric -> Tname -> method->val
    primary_rows: List[dict]
    appendix_a_rows: List[dict]
    appendix_b1_rows: List[dict]
    appendix_b2_rows: List[dict]


def _row_order_names(metric_names: Sequence[str], include_gt: bool) -> List[str]:
    """Canonical row order for all method-wise tables: A–Z, GT (optional), LPIFM."""
    names = sorted(metric_names, key=str.lower)
    if include_gt:
        names.append("GT")
    names.append("LPIFM")
    return names


def _primary_row_for(
    name: str,
    *,
    y_gt: np.ndarray,
    y_pred: np.ndarray,
    t_pred_bt: Mapping[str, float],
    t_gt_bt: Mapping[str, float],
    methods: Sequence[str],
) -> dict:
    cls = classification_scores(y_gt, y_pred)
    rho, tau = rank_corr(t_pred_bt, t_gt_bt, methods)
    return {
        "Method": name,
        **cls,
        "rho (T-BT)": rho,
        "tau (T-BT)": tau,
    }


def _appendix_a_row_for(
    name: str,
    *,
    t_pred: Mapping[str, Mapping[str, float]],
    t_gt: Mapping[str, Mapping[str, float]],
    methods: Sequence[str],
) -> dict:
    row: dict = {"Method": name}
    for key in ("Ti", "T-NR", "T-NW"):
        rho, tau = rank_corr(t_pred[key], t_gt[key], methods)
        row[f"rho ({key})"] = rho
        row[f"tau ({key})"] = tau
    return row


def evaluate(
    gt_path: PathLike,
    pred_path: PathLike,
    metrics_xlsx: PathLike,
    kappa_grid: Sequence[float] = DEFAULT_KAPPA_GRID,
    kappa_calibrate_gt: Optional[PathLike] = None,
    kappa: Optional[float] = None,
    allow_eval_gt_oracle: bool = False,
) -> EvalBundle:
    """Evaluate LPIFM + objective metrics against a report-setting GT.

    κ* selection (mutually exclusive preferred order):
    - ``kappa``: freeze this value (no tie-rate search).
    - ``kappa_calibrate_gt``: select on that GT (train / seen×seen), freeze.
    - ``allow_eval_gt_oracle``: select on the eval GT itself (test-informed).
    """
    if kappa is not None and kappa_calibrate_gt is not None:
        raise ValueError("Pass only one of kappa=... or kappa_calibrate_gt=...")
    if (
        kappa is None
        and kappa_calibrate_gt is None
        and not allow_eval_gt_oracle
    ):
        raise ValueError(
            "kappa* must be provided via kappa=... or kappa_calibrate_gt=...; "
            "pass allow_eval_gt_oracle=True only for explicit test-informed "
            "oracle selection on the eval GT."
        )

    gt_rows = load_gt_json(gt_path)
    validate_label_pairs(gt_rows, source="GT")
    pred_rows = load_pred_json(pred_path)
    y_gt, y_lpifm, pairs = align_pred_to_gt(gt_rows, pred_rows)
    methods, scenes = label_universe(pairs)
    all_metrics = load_metrics_xlsx(metrics_xlsx, methods, scenes)
    metric_names = sorted(all_metrics.keys(), key=str.lower)

    r_tie_gt_eval = float(np.mean(y_gt == LABEL_TIE))

    if kappa is not None:
        kappa_star = _validate_kappa(kappa, where="kappa")
        # B1 rates still need a universe: use eval Label methods/scenes,
        # but rel_err is vs eval GT and is informational only (not selection).
        kappa_rates = {
            float(k): objective_tie_rate(all_metrics, methods, scenes, float(k))
            for k in sorted(kappa_grid)
        }
        if kappa_star not in kappa_rates:
            kappa_rates[kappa_star] = objective_tie_rate(
                all_metrics, methods, scenes, kappa_star
            )
        r_tie_gt_calibrate = r_tie_gt_eval
        cal_methods, cal_scenes = list(methods), list(scenes)
        kappa_source = "fixed"
    elif kappa_calibrate_gt is not None:
        (
            kappa_star,
            kappa_rates,
            r_tie_gt_calibrate,
            cal_methods,
            cal_scenes,
        ) = calibrate_kappa_from_gt(metrics_xlsx, kappa_calibrate_gt, kappa_grid)
        kappa_source = "calibrate_gt"
    else:
        r_tie_gt_calibrate = r_tie_gt_eval
        cal_methods, cal_scenes = list(methods), list(scenes)
        kappa_star, kappa_rates = select_kappa_star(
            all_metrics, methods, scenes, r_tie_gt_calibrate, kappa_grid
        )
        kappa_source = "eval_gt_oracle"

    r_tie_star = kappa_rates[kappa_star]
    kappa_rel_err = kappa_tie_relative_error(r_tie_star, r_tie_gt_calibrate)
    kappa_rel_err_ok = kappa_rel_err <= REL_TIE_ERR_TARGET + 1e-15
    kappa_warning = kappa_calibration_warning(
        kappa_star, r_tie_star, r_tie_gt_calibrate, kappa_rel_err
    )
    if kappa_source == "eval_gt_oracle":
        oracle_msg = (
            "kappa* selected on this eval GT (test-informed oracle). "
            "For a fair blind comparison with LPIFM, pass "
            "--kappa-calibrate-gt <train_seen_seen.json> or --kappa <value>."
        )
        kappa_warning = (
            f"{oracle_msg} {kappa_warning}" if kappa_warning else oracle_msg
        )

    t_gt = all_t_vectors_from_pairwise(pairs, y_gt.tolist(), methods)
    t_lpifm = all_t_vectors_from_pairwise(pairs, y_lpifm.tolist(), methods)

    t_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    metric_preds: Dict[str, np.ndarray] = {}
    for name in metric_names:
        metric_preds[name] = metric_predictions_for_pairs(
            all_metrics[name], pairs, kappa_star, methods
        )
        t_metrics[name] = all_t_vectors_from_metric(
            all_metrics[name], pairs, methods, kappa_star
        )

    # Primary + Appendix A: row order A–Z metrics, then LPIFM (no GT row).
    primary_rows: List[dict] = []
    appendix_a_rows: List[dict] = []
    for name in _row_order_names(metric_names, include_gt=False):
        if name == "LPIFM":
            primary_rows.append(
                _primary_row_for(
                    name,
                    y_gt=y_gt,
                    y_pred=y_lpifm,
                    t_pred_bt=t_lpifm["T-BT"],
                    t_gt_bt=t_gt["T-BT"],
                    methods=methods,
                )
            )
            appendix_a_rows.append(
                _appendix_a_row_for(
                    name, t_pred=t_lpifm, t_gt=t_gt, methods=methods
                )
            )
        else:
            primary_rows.append(
                _primary_row_for(
                    name,
                    y_gt=y_gt,
                    y_pred=metric_preds[name],
                    t_pred_bt=t_metrics[name]["T-BT"],
                    t_gt_bt=t_gt["T-BT"],
                    methods=methods,
                )
            )
            appendix_a_rows.append(
                _appendix_a_row_for(
                    name, t_pred=t_metrics[name], t_gt=t_gt, methods=methods
                )
            )

    # Appendix B1: calibration curve on the universe used to pick / freeze κ*
    appendix_b1_rows = []
    for k in sorted(kappa_rates):
        r = kappa_rates[k]
        appendix_b1_rows.append(
            {
                "kappa": k,
                "r_tie(kappa)": r,
                "|r_tie - r_tie_GT|": abs(r - r_tie_gt_calibrate),
                "is_kappa_star": "*" if abs(k - kappa_star) < 1e-15 else "",
            }
        )

    # Appendix B2: all Excel metrics (same set as primary / appendix A) × κ grid
    # Include kappa* even when it lies off the search grid (e.g. --kappa).
    b2_kappas = sorted(
        {float(k) for k in kappa_grid} | {float(kappa_star)}
    )
    appendix_b2_rows: List[dict] = []
    for mname in metric_names:  # already A–Z
        for k in b2_kappas:
            preds_k = metric_predictions_for_pairs(
                all_metrics[mname], pairs, float(k), methods
            )
            cls = classification_scores(y_gt, preds_k)
            t_bt = t_bt_vector(pairs, preds_k.tolist(), methods)
            rho, tau = rank_corr(t_bt, t_gt["T-BT"], methods)
            star = "*" if abs(float(k) - kappa_star) < 1e-15 else ""
            appendix_b2_rows.append(
                {
                    "Metric": mname,
                    "kappa": float(k),
                    "kappa_mark": star,
                    "macro-F1": cls["macro-F1"],
                    "rho (T-BT)": rho,
                    "tau (T-BT)": tau,
                }
            )

    return EvalBundle(
        methods=methods,
        scenes=scenes,
        pairs=list(pairs),
        y_gt=y_gt,
        y_lpifm=y_lpifm,
        metric_names=metric_names,
        kappa_star=kappa_star,
        kappa_source=kappa_source,
        r_tie_gt=r_tie_gt_eval,
        r_tie_gt_calibrate=r_tie_gt_calibrate,
        kappa_rates=kappa_rates,
        kappa_rel_err=kappa_rel_err,
        kappa_rel_err_ok=kappa_rel_err_ok,
        kappa_warning=kappa_warning,
        kappa_calibrate_methods=list(cal_methods),
        kappa_calibrate_scenes=list(cal_scenes),
        t_gt=t_gt,
        t_lpifm=t_lpifm,
        t_metrics=t_metrics,
        primary_rows=primary_rows,
        appendix_a_rows=appendix_a_rows,
        appendix_b1_rows=appendix_b1_rows,
        appendix_b2_rows=appendix_b2_rows,
    )


# ---------------------------------------------------------------------------
# Excel writers
# ---------------------------------------------------------------------------


def _style_header(ws) -> None:
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def _autofit(ws, min_width: float = 10.0, max_width: float = 28.0) -> None:
    for col in ws.columns:
        letter = col[0].column_letter
        width = min_width
        for cell in col:
            if cell.value is None:
                continue
            width = max(width, min(max_width, len(str(cell.value)) + 2))
        ws.column_dimensions[letter].width = width


def _write_rows(ws, headers: Sequence[str], rows: Sequence[Mapping], float_fmt: str = ".6f") -> None:
    ws.append(list(headers))
    for row in rows:
        out = []
        for h in headers:
            v = row.get(h, "")
            if isinstance(v, float):
                if math.isnan(v):
                    out.append("")
                else:
                    out.append(float(f"{v:{float_fmt}}"))
            else:
                out.append(v)
        ws.append(out)
    _style_header(ws)
    _autofit(ws)


def _kappa_meta_rows(bundle: EvalBundle) -> List[List]:
    """Shared kappa* / rel-err rows for Excel meta/footnote sheets."""
    rel = bundle.kappa_rel_err
    rel_s = "inf" if math.isinf(rel) else float(f"{rel:.6f}")
    rows = [
        ["kappa_star", bundle.kappa_star],
        ["kappa_source", bundle.kappa_source],
        ["r_tie_GT_calibrate", bundle.r_tie_gt_calibrate],
        ["r_tie_GT_eval", bundle.r_tie_gt],
        ["r_tie(kappa_star)", bundle.kappa_rates[bundle.kappa_star]],
        ["rel_err", rel_s],
        ["rel_err_target", REL_TIE_ERR_TARGET],
        ["rel_err_ok", "yes" if bundle.kappa_rel_err_ok else "no"],
        [
            "kappa_calibrate_methods",
            ", ".join(bundle.kappa_calibrate_methods),
        ],
        [
            "kappa_calibrate_scenes",
            ", ".join(bundle.kappa_calibrate_scenes),
        ],
    ]
    if bundle.kappa_warning:
        rows.append(["warning", bundle.kappa_warning])
    return rows


def write_t_vectors_xlsx(bundle: EvalBundle, path: PathLike) -> None:
    """Rows: A–Z metrics, GT, LPIFM. Sheets: T-BT / Ti / T-NR / T-NW."""
    wb = Workbook()
    # remove default later
    default = wb.active
    wb.remove(default)

    row_names = _row_order_names(bundle.metric_names, include_gt=True)
    fusion_cols = list(bundle.methods)

    for tname in ("T-BT", "Ti", "T-NR", "T-NW"):
        ws = wb.create_sheet(tname)
        headers = ["Source"] + fusion_cols
        rows = []
        for src in row_names:
            if src == "GT":
                vec = bundle.t_gt[tname]
            elif src == "LPIFM":
                vec = bundle.t_lpifm[tname]
            else:
                vec = bundle.t_metrics[src][tname]
            rows.append({"Source": src, **{m: vec[m] for m in fusion_cols}})
        _write_rows(ws, headers, rows)

    meta = wb.create_sheet("meta")
    meta.append(["key", "value"])
    for row in _kappa_meta_rows(bundle):
        meta.append(row)
    meta.append(["n_pairs", len(bundle.pairs)])
    meta.append(["methods", ", ".join(bundle.methods)])
    meta.append(["scenes", ", ".join(bundle.scenes)])
    meta.append(["metric_names", ", ".join(bundle.metric_names)])
    meta.append(["n_metrics", len(bundle.metric_names)])
    meta.append(["metrics_workbook", "Objective_Metrics.xlsx (sheet-per-metric)"])
    meta.append(
        [
            "note",
            "κ* frozen from kappa_source (calibrate_gt=train/seen×seen; "
            "fixed; or eval_gt_oracle). MAD uses only eval Label methods & scenes; "
            "Source rows: metrics A–Z, GT, LPIFM. "
            "Objective pipeline: scores → κ·MAD ternary labels → Acc/F1 and all T vectors "
            "(no raw scores in T-BT/Ti/T-NR/T-NW). "
            "GT constraints: no self-pairs, no bidirectional (A,B)+(B,A), "
            "no cross-scene pairs; every scene includes every Label method.",
        ]
    )
    _style_header(meta)
    _autofit(meta)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_primary_xlsx(bundle: EvalBundle, path: PathLike) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "primary"
    headers = [
        "Method",
        "Acc",
        "F1_A",
        "F1_B",
        "F1_Tie",
        "macro-F1",
        "rho (T-BT)",
        "tau (T-BT)",
    ]
    _write_rows(ws, headers, bundle.primary_rows)

    fn = wb.create_sheet("footnote")
    fn.append(["item", "value"])
    for row in _kappa_meta_rows(bundle):
        fn.append(row)
    fn.append(
        [
            "footnote",
            "Acc: 3-class accuracy with ties. F1_A/B/Tie: per-class F1; "
            "macro-F1 = mean of three F1s. rho/tau: Spearman / Kendall tau-b "
            "between predicted and GT T-BT strengths. Objective metrics share "
            "one frozen kappa* (selected on calibrate GT / train seen×seen, "
            "or --kappa; MAD per eval scene over Label methods only); "
            "all downstream metrics (Acc/F1 and T-BT/Ti/T-NR/T-NW) use only "
            "the resulting win/tie/loss labels, never raw scalar scores. "
            "Per-setting kappa* on eval GT is oracle (kappa_source=eval_gt_oracle). "
            "GT forbids self-pairs, bidirectional duplicates, and cross-scene "
            "pairs; each Label scene must cover all Label methods.",
        ]
    )
    _style_header(fn)
    _autofit(fn)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_appendix_a_xlsx(bundle: EvalBundle, path: PathLike) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "appendix_A"
    headers = [
        "Method",
        "rho (Ti)",
        "tau (Ti)",
        "rho (T-NR)",
        "tau (T-NR)",
        "rho (T-NW)",
        "tau (T-NW)",
    ]
    _write_rows(ws, headers, bundle.appendix_a_rows)
    fn = wb.create_sheet("footnote")
    fn.append(["item", "value"])
    for row in _kappa_meta_rows(bundle):
        fn.append(row)
    fn.append(
        [
            "note",
            "Appendix A: rank correlation of Ti / T-NR / T-NW vs GT. "
            "Same frozen kappa* as primary table. Not for main conclusions. "
            "Objective Ti/T-* also come from κ·MAD ternary labels only. "
            "GT constraints: no self/bidirectional/cross-scene pairs; "
            "full method coverage per scene.",
        ]
    )
    _style_header(fn)
    _autofit(fn)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_appendix_b_xlsx(bundle: EvalBundle, path: PathLike) -> None:
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "B1_kappa_calibration"
    _write_rows(
        ws1,
        ["kappa", "r_tie(kappa)", "|r_tie - r_tie_GT|", "is_kappa_star"],
        bundle.appendix_b1_rows,
    )
    ws1.append([])
    for row in _kappa_meta_rows(bundle):
        ws1.append(row)

    ws2 = wb.create_sheet("B2_sensitivity")
    # Present kappa with optional star mark in a readable column.
    rows = []
    for r in bundle.appendix_b2_rows:
        rows.append(
            {
                "Metric": r["Metric"],
                "kappa": f"{r['kappa']:.2f}{r['kappa_mark']}",
                "macro-F1": r["macro-F1"],
                "rho (T-BT)": r["rho (T-BT)"],
                "tau (T-BT)": r["tau (T-BT)"],
            }
        )
    _write_rows(
        ws2,
        ["Metric", "kappa", "macro-F1", "rho (T-BT)", "tau (T-BT)"],
        rows,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_all(
    bundle: EvalBundle,
    out_dir: PathLike,
    prefix: str = "eval",
) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "t_vectors": out / f"{prefix}_T_vectors.xlsx",
        "primary": out / f"{prefix}_primary.xlsx",
        "appendix_a": out / f"{prefix}_appendix_A.xlsx",
        "appendix_b": out / f"{prefix}_appendix_B.xlsx",
    }
    write_t_vectors_xlsx(bundle, paths["t_vectors"])
    write_primary_xlsx(bundle, paths["primary"])
    write_appendix_a_xlsx(bundle, paths["appendix_a"])
    write_appendix_b_xlsx(bundle, paths["appendix_b"])
    return paths


# ---------------------------------------------------------------------------
# Extra objective metrics: VIFF / Nabf / MS-SSIM / SCD / FMI / CC
# fn(ir, vi, fused) -> float  (float64 grayscale arrays in [0, 1])
# ---------------------------------------------------------------------------

try:
    from PIL import Image as _PILImage

    _PIL_OK = True
except ImportError:
    _PIL_OK = False


def _validate_metric_images(*images: np.ndarray) -> None:
    if not images:
        raise ValueError("At least one image is required")
    shape = images[0].shape
    if len(shape) != 2:
        raise ValueError(f"Metric images must be 2-D grayscale arrays, got {shape}")
    for image in images:
        if image.shape != shape:
            raise ValueError(
                f"Metric images must have identical shapes, got {shape} and {image.shape}"
            )
        if not np.isfinite(image).all():
            raise ValueError("Metric images must contain only finite values")


def _load_gray(path: PathLike) -> np.ndarray:
    if not _PIL_OK:
        raise ImportError("Pillow required: pip install Pillow")
    with _PILImage.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def _find_image(directory: Path, scene: str) -> Path:
    matches = [
        directory / f"{scene}{ext}"
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        if (directory / f"{scene}{ext}").exists()
    ]
    if not matches:
        raise FileNotFoundError(f"No image for scene '{scene}' in {directory}")
    if len(matches) > 1:
        raise FileNotFoundError(
            f"Ambiguous images for scene '{scene}' in {directory}: "
            f"{[p.name for p in matches]}"
        )
    return matches[0]


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_flat, b_flat = a.ravel(), b.ravel()
    a_centered = a_flat - a_flat.mean()
    b_centered = b_flat - b_flat.mean()
    denominator = float(
        np.sqrt(
            np.dot(a_centered, a_centered) * np.dot(b_centered, b_centered)
        )
    )
    if denominator <= 1e-15:
        return 0.0
    return float(np.dot(a_centered, b_centered) / denominator)


# ── CC (Eskicioglu & Fisher 1995 / Kumar 2013, eq. 7) ──────────────────────

def metric_cc(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """CC = (r(F, IR) + r(F, VI)) / 2. Higher is better."""
    _validate_metric_images(ir, vi, fused)
    return (_pearson_corr(fused, ir) + _pearson_corr(fused, vi)) / 2.0


# ── SCD (Aslantas & Bendes 2015, eq. 9) ────────────────────────────────────

def metric_scd(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """SCD = r(F - VI, IR) + r(F - IR, VI). Higher is better."""
    _validate_metric_images(ir, vi, fused)
    return _pearson_corr(fused - vi, ir) + _pearson_corr(fused - ir, vi)


# ── MS-SSIM (Wang, Simoncelli & Bovik 2003) ────────────────────────────────

_MS_SSIM_WEIGHTS: Tuple[float, ...] = (
    0.0448,
    0.2856,
    0.3001,
    0.2363,
    0.1333,
)


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0 or sigma <= 0:
        raise ValueError("Gaussian kernel size must be odd and sigma positive")
    coordinates = np.arange(size, dtype=np.float64) - size // 2
    kernel_1d = np.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    kernel = np.outer(kernel_1d, kernel_1d)
    return kernel / kernel.sum()


_SSIM_WINDOW = _gaussian_kernel(11, 1.5)
_MS_SSIM_DOWNSAMPLE = np.full((2, 2), 0.25, dtype=np.float64)


def _ssim_and_cs(ref: np.ndarray, test: np.ndarray) -> Tuple[float, float]:
    """Return mean SSIM and mean contrast-structure using Wang's valid window."""
    if min(ref.shape) < _SSIM_WINDOW.shape[0]:
        raise ValueError(
            f"MS-SSIM image is too small at scale {ref.shape}; "
            f"minimum side is {_SSIM_WINDOW.shape[0]}"
        )
    mu_ref = convolve2d(ref, _SSIM_WINDOW, mode="valid")
    mu_test = convolve2d(test, _SSIM_WINDOW, mode="valid")
    mu_ref_sq = mu_ref * mu_ref
    mu_test_sq = mu_test * mu_test
    mu_cross = mu_ref * mu_test

    var_ref = np.maximum(
        convolve2d(ref * ref, _SSIM_WINDOW, mode="valid") - mu_ref_sq, 0.0
    )
    var_test = np.maximum(
        convolve2d(test * test, _SSIM_WINDOW, mode="valid") - mu_test_sq, 0.0
    )
    covariance = (
        convolve2d(ref * test, _SSIM_WINDOW, mode="valid") - mu_cross
    )

    c1, c2 = 0.01**2, 0.03**2
    luminance = (2.0 * mu_cross + c1) / (mu_ref_sq + mu_test_sq + c1)
    contrast_structure = (2.0 * covariance + c2) / (
        var_ref + var_test + c2
    )
    return (
        float(np.mean(luminance * contrast_structure)),
        float(np.mean(contrast_structure)),
    )


def _ms_ssim_downsample(image: np.ndarray) -> np.ndarray:
    """Wang msssim.m: 2×2 average via imfilter(...,'symmetric','same'), then [::2].

    MATLAB ``imfilter`` implements correlation. SciPy ``convolve2d`` flips the
    kernel, which shifts the even-sized ``same`` crop; use ``correlate2d``.
    """
    filtered = correlate2d(
        image, _MS_SSIM_DOWNSAMPLE, mode="same", boundary="symm"
    )
    return filtered[::2, ::2]


def _ms_ssim_pair(
    ref: np.ndarray,
    fused: np.ndarray,
    weights: Tuple[float, ...] = _MS_SSIM_WEIGHTS,
) -> float:
    """Canonical five-scale MS-SSIM for one reference/fused pair."""
    _validate_metric_images(ref, fused)
    current_ref, current_fused = ref, fused
    mean_ssim: List[float] = []
    mean_cs: List[float] = []
    for level in range(len(weights)):
        ssim_value, cs_value = _ssim_and_cs(current_ref, current_fused)
        mean_ssim.append(ssim_value)
        mean_cs.append(cs_value)
        if level < len(weights) - 1:
            current_ref = _ms_ssim_downsample(current_ref)
            current_fused = _ms_ssim_downsample(current_fused)

    # Negative CS values cannot be raised to fractional powers as real numbers.
    cs = np.maximum(np.asarray(mean_cs[:-1], dtype=np.float64), 0.0)
    final_ssim = max(mean_ssim[-1], 0.0)
    value = np.prod(cs ** np.asarray(weights[:-1])) * (
        final_ssim ** weights[-1]
    )
    return float(value)


def metric_ms_ssim(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """Mean of IR–F and VI–F five-scale MS-SSIM. Higher is better."""
    _validate_metric_images(ir, vi, fused)
    return (_ms_ssim_pair(ir, fused) + _ms_ssim_pair(vi, fused)) / 2.0


# ── Nabf (Kumar modified Petrovic fusion-artifact measure) ──────────────────

_NABF_TD = 2.0
_NABF_WT_MIN = 0.001
_NABF_LG = 1.5
_NABF_NRG = 0.9999
_NABF_KG = 19.0
_NABF_SIGMA_G = 0.5
_NABF_NRA = 0.9995
_NABF_KA = 22.0
_NABF_SIGMA_A = 0.5
_NABF_SOBEL_V = np.asarray(
    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
) / 8.0
_NABF_SOBEL_H = np.asarray(
    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
) / 8.0


def _nabf_edges(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kumar sobel_fn equivalent: 0–255 input and mirror edge extension."""
    scaled = image * 255.0
    vertical = correlate(scaled, _NABF_SOBEL_V, mode="mirror")
    horizontal = correlate(scaled, _NABF_SOBEL_H, mode="mirror")
    strength = np.hypot(horizontal, vertical)

    ratio = np.divide(
        vertical,
        horizontal,
        out=np.zeros_like(vertical),
        where=horizontal != 0,
    )
    vertical_only = (horizontal == 0) & (vertical != 0)
    ratio[vertical_only] = np.copysign(np.inf, vertical[vertical_only])
    orientation = np.arctan(ratio)
    orientation[(vertical == 0) & (horizontal == 0)] = 0.0
    return strength, orientation, vertical


def _nabf_edge_preservation(
    source_strength: np.ndarray,
    source_angle: np.ndarray,
    fused_strength: np.ndarray,
    fused_angle: np.ndarray,
) -> np.ndarray:
    nonzero = (source_strength != 0) & (fused_strength != 0)
    strength_ratio = np.zeros_like(source_strength)
    strength_ratio[nonzero] = np.minimum(
        source_strength[nonzero], fused_strength[nonzero]
    ) / np.maximum(source_strength[nonzero], fused_strength[nonzero])
    angle_similarity = (
        np.abs(np.abs(source_angle - fused_angle) - np.pi / 2.0)
        * 2.0
        / np.pi
    )
    q_strength = _NABF_NRG / (
        1.0
        + np.exp(-_NABF_KG * (strength_ratio - _NABF_SIGMA_G))
    )
    q_angle = _NABF_NRA / (
        1.0 + np.exp(-_NABF_KA * (angle_similarity - _NABF_SIGMA_A))
    )
    return np.sqrt(q_strength * q_angle)


def _nabf_weights(strength: np.ndarray) -> np.ndarray:
    weights = np.full(strength.shape, _NABF_WT_MIN, dtype=np.float64)
    salient = strength >= _NABF_TD
    weights[salient] = strength[salient] ** _NABF_LG
    return weights


def metric_nabf(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """Kumar modified N_AB/F fusion-artifact measure. Lower is better."""
    _validate_metric_images(ir, vi, fused)
    strength_ir, angle_ir, _ = _nabf_edges(ir)
    strength_vi, angle_vi, _ = _nabf_edges(vi)
    strength_fused, angle_fused, _ = _nabf_edges(fused)

    q_ir = _nabf_edge_preservation(
        strength_ir, angle_ir, strength_fused, angle_fused
    )
    q_vi = _nabf_edge_preservation(
        strength_vi, angle_vi, strength_fused, angle_fused
    )
    weight_ir = _nabf_weights(strength_ir)
    weight_vi = _nabf_weights(strength_vi)
    weight_sum = float(np.sum(weight_ir + weight_vi))
    if weight_sum <= 0:
        return 0.0

    artifact = (strength_fused > strength_ir) & (
        strength_fused > strength_vi
    )
    numerator = np.sum(
        artifact
        * ((1.0 - q_ir) * weight_ir + (1.0 - q_vi) * weight_vi)
    )
    return float(numerator / weight_sum)


# ── Fast-FMI (Haghighat et al. 2011; Haghighat & Razian 2014) ──────────────

_FMI_WINDOW = 3
_FMI_CHUNK_SIZE = 4096


def _fmi_gradient_feature(image: np.ndarray) -> np.ndarray:
    """MATLAB gradient(image) one-output equivalent (horizontal derivative)."""
    return np.gradient(image, axis=1)


def _fmi_window_pdf(windows: np.ndarray) -> np.ndarray:
    minimum = windows.min(axis=1, keepdims=True)
    maximum = windows.max(axis=1, keepdims=True)
    span = maximum - minimum
    normalized = np.divide(
        windows - minimum,
        span,
        out=np.ones_like(windows),
        where=span > 0,
    )
    total = normalized.sum(axis=1, keepdims=True)
    return np.divide(
        normalized,
        total,
        out=np.full_like(normalized, 1.0 / normalized.shape[1]),
        where=total > 0,
    )


def _pmf_from_bivariate_cdf(cdf: np.ndarray) -> np.ndarray:
    padded = np.pad(cdf, ((0, 0), (1, 0), (1, 0)), mode="constant")
    pmf = (
        padded[:, 1:, 1:]
        - padded[:, :-1, 1:]
        - padded[:, 1:, :-1]
        + padded[:, :-1, :-1]
    )
    return np.maximum(pmf, 0.0)


def _entropy_rows(probabilities: np.ndarray) -> np.ndarray:
    safe = np.where(probabilities > 0, probabilities, 1.0)
    return -np.sum(
        np.where(probabilities > 0, probabilities * np.log2(safe), 0.0),
        axis=1,
    )


def _fmi_chunk_scores(
    source_windows: np.ndarray, fused_windows: np.ndarray
) -> np.ndarray:
    identical = np.all(source_windows == fused_windows, axis=1)
    source_pdf = _fmi_window_pdf(source_windows)
    fused_pdf = _fmi_window_pdf(fused_windows)
    length = source_pdf.shape[1]

    source_centered = source_pdf - source_pdf.mean(axis=1, keepdims=True)
    fused_centered = fused_pdf - fused_pdf.mean(axis=1, keepdims=True)
    corr_numerator = np.sum(source_centered * fused_centered, axis=1)
    corr_denominator = np.sqrt(
        np.sum(source_centered**2, axis=1)
        * np.sum(fused_centered**2, axis=1)
    )
    correlation = np.divide(
        corr_numerator,
        corr_denominator,
        out=np.zeros_like(corr_numerator),
        where=(corr_denominator > 0) & (corr_numerator != 0),
    )

    source_cdf = np.cumsum(source_pdf, axis=1)
    fused_cdf = np.cumsum(fused_pdf, axis=1)
    upper_cdf = np.minimum(
        fused_cdf[:, :, None], source_cdf[:, None, :]
    )
    lower_cdf = np.maximum(
        fused_cdf[:, :, None] + source_cdf[:, None, :] - 1.0, 0.0
    )
    upper_pmf = _pmf_from_bivariate_cdf(upper_cdf)
    lower_pmf = _pmf_from_bivariate_cdf(lower_cdf)
    independent = fused_pdf[:, :, None] * source_pdf[:, None, :]

    support = np.arange(1, length + 1, dtype=np.float64)
    source_mean = source_pdf @ support
    fused_mean = fused_pdf @ support
    source_sd = np.sqrt(
        np.maximum(source_pdf @ (support**2) - source_mean**2, 0.0)
    )
    fused_sd = np.sqrt(
        np.maximum(fused_pdf @ (support**2) - fused_mean**2, 0.0)
    )
    sd_product = source_sd * fused_sd

    independent_cdf = fused_cdf[:, :, None] * source_cdf[:, None, :]
    upper_covariance = np.sum(upper_cdf - independent_cdf, axis=(1, 2))
    lower_covariance = np.sum(lower_cdf - independent_cdf, axis=(1, 2))
    upper_corr = np.divide(
        upper_covariance,
        sd_product,
        out=np.zeros_like(upper_covariance),
        where=sd_product > 0,
    )
    lower_corr = np.divide(
        lower_covariance,
        sd_product,
        out=np.zeros_like(lower_covariance),
        where=sd_product > 0,
    )

    positive_weight = np.divide(
        correlation,
        upper_corr,
        out=np.zeros_like(correlation),
        where=(correlation >= 0) & (upper_corr > 0),
    )
    negative_weight = np.divide(
        correlation,
        lower_corr,
        out=np.zeros_like(correlation),
        where=(correlation < 0) & (lower_corr < 0),
    )
    positive_weight = np.clip(positive_weight, 0.0, 1.0)
    negative_weight = np.clip(negative_weight, 0.0, 1.0)
    weight = np.where(correlation >= 0, positive_weight, negative_weight)
    bound = np.where(
        (correlation >= 0)[:, None, None], upper_pmf, lower_pmf
    )
    joint = weight[:, None, None] * bound + (
        1.0 - weight[:, None, None]
    ) * independent
    joint /= np.maximum(joint.sum(axis=(1, 2), keepdims=True), 1e-30)

    source_entropy = _entropy_rows(source_pdf)
    fused_entropy = _entropy_rows(fused_pdf)
    joint_entropy = _entropy_rows(joint.reshape(joint.shape[0], -1))
    mutual_information = np.maximum(
        source_entropy + fused_entropy - joint_entropy, 0.0
    )
    entropy_sum = source_entropy + fused_entropy
    normalized_mi = np.divide(
        2.0 * mutual_information,
        entropy_sum,
        out=np.zeros_like(mutual_information),
        where=entropy_sum > 0,
    )
    normalized_mi = np.clip(normalized_mi, 0.0, 1.0)
    normalized_mi[identical] = 1.0
    return normalized_mi


def _fmi_pair(
    source_feature: np.ndarray,
    fused_feature: np.ndarray,
    window: int = _FMI_WINDOW,
) -> float:
    if window <= 0 or window % 2 == 0:
        raise ValueError("FMI window size must be a positive odd integer")
    if min(source_feature.shape) < window:
        raise ValueError(
            f"FMI image {source_feature.shape} is smaller than window {window}"
        )
    source_windows = np.lib.stride_tricks.sliding_window_view(
        source_feature, (window, window)
    )
    fused_windows = np.lib.stride_tricks.sliding_window_view(
        fused_feature, (window, window)
    )
    # MATLAB aSub(:) is column-major; transpose last two axes then C-ravel.
    source_windows = source_windows.transpose(0, 1, 3, 2).reshape(
        -1, window * window
    )
    fused_windows = fused_windows.transpose(0, 1, 3, 2).reshape(
        -1, window * window
    )
    score_sum = 0.0
    for start in range(0, len(source_windows), _FMI_CHUNK_SIZE):
        stop = min(start + _FMI_CHUNK_SIZE, len(source_windows))
        scores = _fmi_chunk_scores(
            source_windows[start:stop], fused_windows[start:stop]
        )
        score_sum += float(scores.sum())
    return score_sum / len(source_windows)


def metric_fmi(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """Normalized local gradient Fast-FMI, window=3. Higher is better.

    This is the ``feature='gradient'`` variant. It follows the authors'
    window-wise PDF, Fréchet-bound joint-PDF, MI normalization, and spatial
    averaging rather than using a global feature histogram.
    """
    _validate_metric_images(ir, vi, fused)
    ir_feature = _fmi_gradient_feature(ir)
    vi_feature = _fmi_gradient_feature(vi)
    fused_feature = _fmi_gradient_feature(fused)
    return (
        _fmi_pair(ir_feature, fused_feature)
        + _fmi_pair(vi_feature, fused_feature)
    ) / 2.0


# ── VIFF (Han et al. 2013 official four-scale implementation) ──────────────

_VIFF_WEIGHTS = np.asarray([1.0, 0.0, 0.15, 1.0], dtype=np.float64) / 2.15
_VIFF_SIGMA_N_SQ = 0.005 * 255.0 * 255.0
_VIFF_C = 1e-7


def _viff_components(
    reference: np.ndarray, fused: np.ndarray
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Port of Han's ComVidVindG: return VID, VIND, and gain per scale."""
    current_ref = reference * 255.0
    current_fused = fused * 255.0
    vid_scales: List[np.ndarray] = []
    vind_scales: List[np.ndarray] = []
    gain_scales: List[np.ndarray] = []

    for scale in range(1, 5):
        size = 2 ** (5 - scale) + 1
        window = _gaussian_kernel(size, size / 5.0)
        if scale > 1:
            current_ref = convolve2d(current_ref, window, mode="valid")[
                ::2, ::2
            ]
            current_fused = convolve2d(
                current_fused, window, mode="valid"
            )[::2, ::2]
        if min(current_ref.shape) < size:
            raise ValueError(
                f"VIFF image became too small at scale {scale}: "
                f"{current_ref.shape}, window={size}"
            )

        mean_ref = convolve2d(current_ref, window, mode="valid")
        mean_fused = convolve2d(current_fused, window, mode="valid")
        var_ref = np.maximum(
            convolve2d(current_ref * current_ref, window, mode="valid")
            - mean_ref**2,
            0.0,
        )
        var_fused = np.maximum(
            convolve2d(current_fused * current_fused, window, mode="valid")
            - mean_fused**2,
            0.0,
        )
        covariance = (
            convolve2d(current_ref * current_fused, window, mode="valid")
            - mean_ref * mean_fused
        )
        gain = covariance / (var_ref + 1e-10)
        distortion_var = var_fused - gain * covariance

        low_ref = var_ref < 1e-10
        gain[low_ref] = 0.0
        distortion_var[low_ref] = var_fused[low_ref]
        var_ref[low_ref] = 0.0

        low_fused = var_fused < 1e-10
        gain[low_fused] = 0.0
        distortion_var[low_fused] = 0.0

        negative_gain = gain < 0.0
        distortion_var[negative_gain] = var_fused[negative_gain]
        gain[negative_gain] = 0.0
        distortion_var[distortion_var <= 1e-10] = 1e-10

        vid_scales.append(
            np.log10(
                1.0
                + gain**2
                * var_ref
                / (distortion_var + _VIFF_SIGMA_N_SQ)
            )
        )
        vind_scales.append(
            np.log10(1.0 + var_ref / _VIFF_SIGMA_N_SQ)
        )
        gain_scales.append(gain)

    return vid_scales, vind_scales, gain_scales


def metric_viff(ir: np.ndarray, vi: np.ndarray, fused: np.ndarray) -> float:
    """Han four-scale visual information fidelity for fusion. Higher is better."""
    _validate_metric_images(ir, vi, fused)
    ir_vid, ir_vind, ir_gain = _viff_components(ir, fused)
    vi_vid, vi_vind, vi_gain = _viff_components(vi, fused)
    scale_values = np.zeros(4, dtype=np.float64)
    for scale in range(4):
        choose_ir = ir_gain[scale] < vi_gain[scale]
        selected_vid = np.where(choose_ir, ir_vid[scale], vi_vid[scale])
        selected_vind = np.where(choose_ir, ir_vind[scale], vi_vind[scale])
        numerator = float(np.sum(selected_vid + _VIFF_C))
        denominator = float(np.sum(selected_vind + _VIFF_C))
        scale_values[scale] = (
            numerator / denominator if denominator > 0 else 0.0
        )
    return float(np.dot(scale_values, _VIFF_WEIGHTS))


MetricFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], float]
EXTRA_METRICS: Dict[str, MetricFunction] = {
    "VIFF": metric_viff,
    "Nabf": metric_nabf,
    "MS-SSIM": metric_ms_ssim,
    "SCD": metric_scd,
    "FMI": metric_fmi,
    "CC": metric_cc,
}


def _resolve_extra_metric_name(name: str) -> str:
    """Map a user/sheet name onto the EXTRA_METRICS key (case / punctuation)."""
    target = _normalize_metric_key(name)
    for key in EXTRA_METRICS:
        if _normalize_metric_key(key) == target:
            return key
    raise KeyError(name)


def _resolve_vifb13_metric_name(name: str) -> str:
    """Map a user/sheet name onto the VIFB13_METRICS key (case / punctuation)."""
    target = _normalize_metric_key(name)
    for key in VIFB13_METRICS:
        if _normalize_metric_key(key) == target:
            return key
    raise KeyError(name)


def _parse_metric_name_list(raw: Optional[str]) -> Optional[List[str]]:
    """Parse comma-separated metric names; ``none`` / ``-`` / empty → []."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"none", "-"}:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def compute_extra_metrics(
    images_dir: PathLike,
    methods: Sequence[str],
    scenes: Sequence[str],
    metric_names: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute selected EXTRA metrics (grayscale [0,1] loader)."""
    if metric_names is None:
        selected = list(EXTRA_METRICS)
    else:
        selected = []
        unknown: List[str] = []
        for name in metric_names:
            try:
                selected.append(_resolve_extra_metric_name(name))
            except KeyError:
                # Point VIFB-13 names at the dedicated path rather than silent fail.
                try:
                    _resolve_vifb13_metric_name(name)
                    unknown.append(
                        f"{name} (VIFB-13 — use --compute-vifb13 / --vifb13-metrics)"
                    )
                except KeyError:
                    unknown.append(name)
        if unknown:
            raise ValueError(
                f"Unknown extra metrics {unknown}; available: {list(EXTRA_METRICS)}"
            )
    base = Path(images_dir)
    results: Dict[str, Dict[str, Dict[str, float]]] = {
        name: {} for name in selected
    }
    for scene_index, scene in enumerate(scenes, start=1):
        print(f"  scene {scene_index}/{len(scenes)}: {scene}")
        ir = _load_gray(_find_image(base / "IR", scene))
        vi = _load_gray(_find_image(base / "VI", scene))
        _validate_metric_images(ir, vi)
        for name in selected:
            results[name][scene] = {}
        for method in methods:
            fused = _load_gray(_find_image(base / method, scene))
            _validate_metric_images(ir, vi, fused)
            for name in selected:
                value = float(EXTRA_METRICS[name](ir, vi, fused))
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite {name}: scene={scene}, method={method}"
                    )
                results[name][scene][method] = value
    return results


def _vifb13_eval_one(
    args: Tuple[str, str, str, Tuple[str, ...]],
) -> Tuple[str, str, Dict[str, float]]:
    """Worker: compute selected VIFB-13 metrics for one (scene, method)."""
    dataset_root, scene, method, metric_names = args
    root = Path(dataset_root)
    ir = load_vifb_image(_find_vifb_image(root / "IR", scene))
    vi = load_vifb_image(_find_vifb_image(root / "VI", scene))
    fused = load_vifb_image(_find_vifb_image(root / method, scene))
    if fused.shape[:2] != ir.shape[:2] or vi.shape[:2] != ir.shape[:2]:
        raise ValueError(
            f"Shape mismatch scene={scene} method={method}: "
            f"IR{ir.shape} VI{vi.shape} F{fused.shape}"
        )
    out: Dict[str, float] = {}
    for name in metric_names:
        value = float(VIFB13_METRICS[name](ir, vi, fused))
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {name}: scene={scene}, method={method}")
        out[name] = value
    return scene, method, out


def compute_vifb13_metrics(
    images_dir: PathLike,
    methods: Sequence[str],
    scenes: Sequence[str],
    metric_names: Optional[Sequence[str]] = None,
    *,
    workers: Optional[int] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute VIFB-13 metrics with float64 0–255 RGB loader (MATLAB parity)."""
    if metric_names is None:
        selected = list(VIFB13_SHEET_NAMES)
    else:
        selected = []
        unknown: List[str] = []
        for name in metric_names:
            try:
                selected.append(_resolve_vifb13_metric_name(name))
            except KeyError:
                unknown.append(name)
        if unknown:
            raise ValueError(
                f"Unknown VIFB-13 metrics {unknown}; "
                f"available: {list(VIFB13_SHEET_NAMES)}"
            )
    base = Path(images_dir)
    results: Dict[str, Dict[str, Dict[str, float]]] = {
        name: {scene: {} for scene in scenes} for name in selected
    }
    tasks = [
        (str(base), scene, method, tuple(selected))
        for scene in scenes
        for method in methods
    ]
    total = len(tasks)
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4)))
    workers = max(1, int(workers))

    print(f"  VIFB-13 jobs={total} workers={workers}", flush=True)
    if workers == 1 or total <= 1:
        done = 0
        for task in tasks:
            scene, method, values = _vifb13_eval_one(task)
            for name, value in values.items():
                results[name][scene][method] = value
            done += 1
            if done % 25 == 0 or done == total:
                print(f"  completed {done}/{total}", flush=True)
        return results

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_vifb13_eval_one, task) for task in tasks]
        for fut in as_completed(futures):
            scene, method, values = fut.result()
            for name, value in values.items():
                results[name][scene][method] = value
            done += 1
            if done % 25 == 0 or done == total:
                print(f"  completed {done}/{total}", flush=True)
    return results


def _metrics_workbook_universe(
    metrics_xlsx: PathLike,
) -> Tuple[List[str], List[str]]:
    """Read the complete method/scene universe from the first metric sheet."""
    wb = openpyxl.load_workbook(metrics_xlsx, data_only=True, read_only=True)
    try:
        for sheet_name in wb.sheetnames:
            rows = list(wb[sheet_name].iter_rows(values_only=True))
            if not rows or not rows[0] or rows[0][0] is None:
                continue
            methods = [str(value) for value in rows[0][1:] if value is not None]
            scenes = [
                str(row[0]) for row in rows[1:] if row and row[0] is not None
            ]
            if methods and scenes:
                return methods, scenes
    finally:
        wb.close()
    raise ValueError(f"No method/scene table found in {metrics_xlsx}")


def append_extra_metrics_to_xlsx(
    metrics_xlsx: PathLike,
    extra: Mapping[str, Mapping[str, Mapping[str, float]]],
    methods: Sequence[str],
    scenes: Sequence[str],
    *,
    overwrite: bool = True,
) -> None:
    """Replace selected metric sheets so corrected scores cannot remain stale."""
    wb = openpyxl.load_workbook(metrics_xlsx)
    changed = False
    for metric_name, scene_map in extra.items():
        target_key = _normalize_metric_key(metric_name)
        matches = [
            name
            for name in wb.sheetnames
            if _normalize_metric_key(name) == target_key
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous existing sheets for '{metric_name}': {matches}"
            )
        if matches:
            if not overwrite:
                continue
            del wb[matches[0]]
        ws = wb.create_sheet(metric_name)
        ws.append(["Image/Method", *methods])
        for scene in scenes:
            scores = scene_map.get(scene)
            if scores is None:
                raise ValueError(
                    f"Missing computed scene '{scene}' for {metric_name}"
                )
            missing = [method for method in methods if method not in scores]
            if missing:
                raise ValueError(
                    f"Missing {metric_name} scores for {scene}: {missing}"
                )
            ws.append([scene, *[scores[method] for method in methods]])
        _style_header(ws)
        _autofit(ws)
        changed = True
    if changed:
        wb.save(metrics_xlsx)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate fusion metrics vs GT/LPIFM under the LPIFM protocol."
    )
    p.add_argument(
        "--gt",
        required=True,
        help=(
            "GT pairwise JSON (a_path, b_path, label). "
            "Must be one-directional only: no self-pairs, no (A,B)+(B,A), "
            "same-scene endpoints; every scene covers all C(M,2) method pairs."
        ),
    )
    p.add_argument(
        "--pred",
        required=True,
        help="LPIFM prediction JSON (a_path, b_path, predict_label)",
    )
    p.add_argument(
        "--metrics-xlsx",
        default="Objective_Metrics.xlsx",
        help=(
            "Objective fusion metrics Excel (one sheet per metric). "
            "Default: Objective_Metrics.xlsx (VIFB-13 + VIFF/Nabf/MS-SSIM/SCD/FMI/CC)."
        ),
    )
    p.add_argument(
        "--out-dir",
        default="eval_outputs",
        help=(
            "Directory for the four output xlsx files. "
            "Common pattern: eval_outputs/<prefix> with matching --prefix."
        ),
    )
    p.add_argument(
        "--prefix",
        default="eval",
        help="Filename prefix (e.g. all_images_all_methods → <prefix>_primary.xlsx)",
    )
    p.add_argument(
        "--images-dir",
        default=None,
        help=(
            "VIFB-layout image root for (re)computing metric sheets: "
            "<dir>/IR/<scene>, <dir>/VI/<scene>, <dir>/<Method>/<scene>. "
            "Use with --compute-vifb13 and/or --extra-metrics."
        ),
    )
    p.add_argument(
        "--compute-vifb13",
        action="store_true",
        help=(
            "With --images-dir: (re)compute VIFB-13 sheets via lpifm.vifb13 "
            "(float64 0–255 RGB) and merge into --metrics-xlsx before evaluation."
        ),
    )
    p.add_argument(
        "--vifb13-metrics",
        default=None,
        help=(
            "Comma-separated VIFB-13 subset for --compute-vifb13 "
            f"(default: all {len(VIFB13_SHEET_NAMES)}). "
            f"Available: {', '.join(VIFB13_SHEET_NAMES)}"
        ),
    )
    p.add_argument(
        "--extra-metrics",
        default=None,
        help=(
            "Comma-separated EXTRA metrics computed with --images-dir "
            "(grayscale [0,1]). Default: all six when --images-dir is set "
            "without --compute-vifb13; none when only --compute-vifb13. "
            "Use 'none' to skip. "
            f"Available: {', '.join(EXTRA_METRICS)}"
        ),
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Process-pool size for --compute-vifb13 "
            "(default: min(8, CPU count); use 1 for serial)."
        ),
    )
    p.add_argument(
        "--kappa-grid",
        default=",".join(f"{k:g}" for k in DEFAULT_KAPPA_GRID),
        help=(
            "Comma-separated kappa candidates "
            f"(default: dense grid {DEFAULT_KAPPA_GRID[0]:g}..{DEFAULT_KAPPA_GRID[-1]:g})"
        ),
    )
    p.add_argument(
        "--kappa-calibrate-gt",
        default=None,
        help=(
            "GT JSON used to select kappa* (required protocol: "
            "seen-images × seen-methods only — exclude held-out scenes "
            "AND held-out methods; e.g. "
            "Dataset/VIFB/VIFB_labels_seen_images_seen_methods_pairwise.json). "
            "Self-pairs / bidirectional duplicates are canonicalized. "
            "kappa* is then frozen for --gt. Not the same as All-I/All-M."
        ),
    )
    p.add_argument(
        "--kappa",
        type=float,
        default=None,
        help=(
            "Freeze kappa* to this value (skip tie-rate search). "
            "Mutually exclusive with --kappa-calibrate-gt. "
            "Paper freeze: 0.09."
        ),
    )
    p.add_argument(
        "--allow-eval-gt-oracle",
        action="store_true",
        help=(
            "Allow selecting kappa* on the eval GT itself (test-informed). "
            "Not the default protocol; prefer --kappa-calibrate-gt or --kappa."
        ),
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    kappa_grid = _parse_kappa_grid(args.kappa_grid)

    if args.compute_vifb13 and not args.images_dir:
        raise ValueError("--compute-vifb13 requires --images-dir")
    if args.vifb13_metrics is not None and not args.compute_vifb13:
        raise ValueError("--vifb13-metrics requires --compute-vifb13")
    if args.workers is not None and not args.compute_vifb13:
        raise ValueError("--workers applies to --compute-vifb13")

    if args.images_dir or args.compute_vifb13:
        methods, scenes = _metrics_workbook_universe(args.metrics_xlsx)

        if args.compute_vifb13:
            vifb_names = _parse_metric_name_list(args.vifb13_metrics)
            if vifb_names is None:
                vifb_names = list(VIFB13_SHEET_NAMES)
            if not vifb_names:
                raise ValueError(
                    "--vifb13-metrics must be non-empty with --compute-vifb13"
                )
            print(
                f"Computing VIFB-13 ({', '.join(vifb_names)}) "
                f"for {len(methods)} methods × {len(scenes)} scenes"
            )
            vifb = compute_vifb13_metrics(
                args.images_dir,
                methods,
                scenes,
                metric_names=vifb_names,
                workers=args.workers,
            )
            append_extra_metrics_to_xlsx(
                args.metrics_xlsx, vifb, methods, scenes, overwrite=True
            )
            print(f"Updated VIFB-13 sheets in {args.metrics_xlsx}")

        extra_names = _parse_metric_name_list(args.extra_metrics)
        if extra_names is None:
            # Legacy: --images-dir alone recomputes all EXTRA metrics.
            # With --compute-vifb13 only, skip extras unless user lists them.
            extra_names = [] if args.compute_vifb13 else list(EXTRA_METRICS)
        if extra_names:
            if not args.images_dir:
                raise ValueError("--extra-metrics requires --images-dir")
            print(
                f"Computing extra metrics ({', '.join(extra_names)}) "
                f"for {len(methods)} methods × {len(scenes)} scenes"
            )
            extra = compute_extra_metrics(
                args.images_dir,
                methods,
                scenes,
                metric_names=extra_names,
            )
            append_extra_metrics_to_xlsx(
                args.metrics_xlsx, extra, methods, scenes, overwrite=True
            )
            print(f"Updated extra metric sheets in {args.metrics_xlsx}")
        elif args.images_dir and not args.compute_vifb13:
            raise ValueError(
                "--images-dir set but nothing to compute: pass --compute-vifb13 "
                "and/or --extra-metrics (or omit --extra-metrics for all six extras)"
            )

    bundle = evaluate(
        gt_path=args.gt,
        pred_path=args.pred,
        metrics_xlsx=args.metrics_xlsx,
        kappa_grid=kappa_grid,
        kappa_calibrate_gt=args.kappa_calibrate_gt,
        kappa=args.kappa,
        allow_eval_gt_oracle=args.allow_eval_gt_oracle,
    )
    paths = write_all(bundle, args.out_dir, prefix=args.prefix)

    print(f"Label methods ({len(bundle.methods)}): {', '.join(bundle.methods)}")
    print(f"Label scenes  ({len(bundle.scenes)}): {', '.join(bundle.scenes)}")
    print(f"Pairs: {len(bundle.pairs)}")
    print(
        f"Objective metrics ({len(bundle.metric_names)}): "
        f"{', '.join(bundle.metric_names)}"
    )
    print(f"kappa_source = {bundle.kappa_source}")
    print(f"r_tie_GT_calibrate = {bundle.r_tie_gt_calibrate:.6f}")
    print(f"r_tie_GT_eval      = {bundle.r_tie_gt:.6f}")
    rel = bundle.kappa_rel_err
    rel_s = "inf" if math.isinf(rel) else f"{100.0 * rel:.2f}%"
    print(
        f"kappa*   = {bundle.kappa_star:g}  "
        f"(r_tie={bundle.kappa_rates[bundle.kappa_star]:.6f}, "
        f"rel_err={rel_s}, target={100.0 * REL_TIE_ERR_TARGET:.0f}%)"
    )
    if bundle.kappa_warning:
        print(f"WARNING: {bundle.kappa_warning}")
    print("Wrote:")
    for k, path in paths.items():
        print(f"  [{k}] {path}")


if __name__ == "__main__":
    main()
