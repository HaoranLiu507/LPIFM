"""Ternary Bradley–Terry (T-BT) ranking from pairwise A/B/Tie decisions."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

LABEL_A, LABEL_B, LABEL_TIE = 0, 1, 2


def parse_method_scene(path: str) -> Tuple[str, str]:
    """'Method/scene.jpg' -> (method, scene)."""
    normalized = str(path).replace("\\", "/")
    method, fname = normalized.split("/", 1)
    scene = Path(fname).stem
    return method, scene


def _require_aligned_pairs_labels(
    pairs: Sequence[dict], labels: Sequence[int], *, where: str
) -> None:
    if len(pairs) != len(labels):
        raise ValueError(
            f"{where}: pairs length {len(pairs)} != labels length {len(labels)}"
        )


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
        ja, _ = parse_method_scene(r["a_path"])
        jb, _ = parse_method_scene(r["b_path"])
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
    """Fit T-BT strengths π for each method from ternary pairwise labels."""
    W = build_win_matrix(pairs, labels, methods)
    pi = fit_bradley_terry(W)
    return {m: float(pi[i]) for i, m in enumerate(methods)}
