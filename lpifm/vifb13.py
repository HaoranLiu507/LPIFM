"""VIFB-13 objective metrics: line-by-line ports of vendor MATLAB ``metrics/*.m``.

API: ``fn(ir, vi, fused) -> float`` with float arrays in 0–255, shape HxW or HxWx3.
MATLAB calls ``metricsX(imgVI, imgIR, sFused)``; ports map ``(ir, vi, fused) → (vi, ir, fused)``.

When inputs are RGB (HxWx3), most metrics follow the VIFB wrapper pattern: evaluate each
channel and average (not a single rgb2gray). Spatial_frequency uses MATLAB's
``[m,n]=size(HxWx3)`` quirk (Fortran-order reshape to H×(W*C)).

Image I/O helpers (``to_vifb_float``, ``load_vifb_image``, ``find_image``) match
VIFB ``double(imread(...))`` — float64 0–255, keep RGB; do not use grayscale [0,1]
loaders meant for the six EXTRA metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Union

import numpy as np
from PIL import Image
from scipy import ndimage, signal

PathLike = Union[str, Path]

Array = np.ndarray
MetricFn = Callable[[Array, Array, Array], float]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _as_float64(x: Array) -> Array:
    return np.asarray(x, dtype=np.float64)


def _channels(x: Array) -> List[Array]:
    """Yield 2D planes; HxWxC → C planes, HxW → one plane."""
    x = _as_float64(x)
    if x.ndim == 2:
        return [x]
    if x.ndim == 3:
        if x.shape[2] == 1:
            return [x[:, :, 0]]
        return [x[:, :, k] for k in range(x.shape[2])]
    raise ValueError(f"Expected HxW or HxWxC, got {x.shape}")


def _pair_channels(a: Array, b: Array, fused: Array) -> List[tuple[Array, Array, Array]]:
    """Reproduce VIFB RGB branching (b / b1) for per-channel then mean."""
    fused = _as_float64(fused)
    a = _as_float64(a)
    b = _as_float64(b)
    b_fused = 1 if fused.ndim == 2 or fused.shape[-1] == 1 else fused.shape[-1]
    b1 = 1 if b.ndim == 2 or b.shape[-1] == 1 else b.shape[-1]

    if b_fused == 1:
        fa = a[:, :, 0] if a.ndim == 3 else a
        fb = b[:, :, 0] if b.ndim == 3 else b
        ff = fused[:, :, 0] if fused.ndim == 3 else fused
        return [(fa, fb, ff)]

    out: List[tuple[Array, Array, Array]] = []
    for k in range(b_fused):
        fa = a[:, :, k] if a.ndim == 3 and a.shape[-1] > 1 else (a[:, :, 0] if a.ndim == 3 else a)
        if b1 == 1:
            fb = b[:, :, 0] if b.ndim == 3 else b
        else:
            fb = b[:, :, k]
        ff = fused[:, :, k]
        out.append((fa, fb, ff))
    return out


def _mean_over_channels(fn: Callable[..., float], ir: Array, vi: Array, fused: Array) -> float:
    """Apply ``fn(vi_ch, ir_ch, fused_ch)`` per MATLAB channel rules, then mean."""
    # _pair_channels(vi, ir, fused) matches MATLAB metricsX(imgVI, imgIR, sFused)
    pairs = _pair_channels(vi, ir, fused)
    vals = [fn(a, b, f) for a, b, f in pairs]
    return float(np.mean(vals))


def _matlab_im2double(x: Array) -> Array:
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        return x.astype(np.float64) / float(info.max)
    return x.astype(np.float64)


def _matlab_round(x: Array) -> Array:
    """MATLAB ``round``: halves away from zero (not banker's rounding)."""
    x = _as_float64(x)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _normalize1(data: Array) -> Array:
    """MATLAB ``normalize1``: remap to [0, 255] with MATLAB ``round``."""
    data = _as_float64(data)
    da = float(np.max(data))
    xiao = float(np.min(data))
    if da == 0.0 and xiao == 0.0:
        return data
    return _matlab_round((data - xiao) / (da - xiao) * 255.0)


def _fspecial_gaussian(size: int = 11, sigma: float = 1.5) -> Array:
    ax = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return g / g.sum()


def _fspecial_sobel() -> Array:
    return np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])


def _imfilter_replicate(img: Array, kernel: Array) -> Array:
    return ndimage.correlate(_as_float64(img), _as_float64(kernel), mode="nearest")


def _filter2(kernel: Array, img: Array, mode: str = "same") -> Array:
    """MATLAB ``filter2`` (correlation)."""
    img = _as_float64(img)
    kernel = _as_float64(kernel)
    if mode == "same":
        # fftconvolve is much faster for large kernels (Qcb 31×31 Gaussians).
        if kernel.size >= 25:
            return signal.fftconvolve(img, kernel, mode="same")
        return ndimage.correlate(img, kernel, mode="constant", cval=0.0)
    if mode == "valid":
        return signal.correlate2d(img, kernel, mode="valid", boundary="fill", fillvalue=0.0)
    raise ValueError(f"Unsupported filter2 mode {mode!r}")


def _freqspace_meshgrid(hang: int, lie: int) -> tuple[Array, Array]:
    def _freq_vec(n: int) -> Array:
        if n % 2 == 0:
            return -1.0 + (2.0 / n) * np.arange(n, dtype=np.float64)
        return (-(n - 1) / n) + (2.0 / n) * np.arange(n, dtype=np.float64)

    u, v = np.meshgrid(_freq_vec(lie), _freq_vec(hang))
    return u, v


def _matlab_gradient(band: Array, dx: float = 1.0, dy: float = 1.0) -> tuple[Array, Array]:
    band = _as_float64(band)
    dzdy, dzdx = np.gradient(band, dy, dx, edge_order=1)
    return dzdx, dzdy


def _nonstandard_mse(a: Array, b: Array) -> float:
    a = _as_float64(a)
    b = _as_float64(b)
    m, n = a.shape
    return float(np.sqrt(np.sum((a - b) ** 2)) / (m * n))


def _blkproc(img: Array, block: int, fun: Callable[[Array], float]) -> Array:
    """MATLAB ``blkproc`` with zero padding so the image divides into full blocks.

    VIFB passes ``[0 0]`` border; MATLAB still zero-pads trailing partial tiles
    (unlike a floor-only crop).
    """
    img = _as_float64(img)
    hang, lie = img.shape
    H = int(np.ceil(hang / block))
    L = int(np.ceil(lie / block))
    padded = np.zeros((H * block, L * block), dtype=np.float64)
    padded[:hang, :lie] = img
    tiles = padded.reshape(H, block, L, block).swapaxes(1, 2)
    out = np.empty((H, L), dtype=np.float64)
    for i in range(H):
        for j in range(L):
            out[i, j] = fun(tiles[i, j])
    return out


def _blkproc_sum_pow(img: Array, block: int, alpha: float) -> Array:
    """Vectorized ``blkproc`` of ``sum(sum(x.^alpha))`` with zero padding."""
    img = _as_float64(img)
    hang, lie = img.shape
    H = int(np.ceil(hang / block))
    L = int(np.ceil(lie / block))
    padded = np.zeros((H * block, L * block), dtype=np.float64)
    padded[:hang, :lie] = img
    tiles = padded.reshape(H, block, L, block).swapaxes(1, 2)
    return np.sum(tiles ** alpha, axis=(2, 3))


def _blkproc_mean_sq(img: Array, block: int) -> Array:
    """Vectorized ``blkproc`` of ``mean2(x.^2)`` with zero padding."""
    img = _as_float64(img)
    hang, lie = img.shape
    H = int(np.ceil(hang / block))
    L = int(np.ceil(lie / block))
    padded = np.zeros((H * block, L * block), dtype=np.float64)
    padded[:hang, :lie] = img
    tiles = padded.reshape(H, block, L, block).swapaxes(1, 2)
    return np.mean(tiles ** 2, axis=(2, 3))


def _hist256_floor(img: Array) -> Array:
    idx = np.clip(np.floor(_as_float64(img)).astype(np.int64), 0, 255)
    return np.bincount(idx.ravel(), minlength=256).astype(np.float64)


def _hist256_index(img: Array) -> Array:
    """Cross-entropy style: MATLAB indexes ``G(i,j)+1`` (integer-valued doubles)."""
    idx = np.clip(np.rint(_as_float64(img)).astype(np.int64), 0, 255)
    return np.bincount(idx.ravel(), minlength=256).astype(np.float64)


# ---------------------------------------------------------------------------
# Per-plane metric cores (MATLAB single-channel helpers)
# ---------------------------------------------------------------------------

def _ce_plane(img: Array, fused: Array) -> float:
    g1 = _as_float64(img)
    g2 = _as_float64(fused)
    m1, n1 = g1.shape
    x1 = _hist256_index(g1)
    x2 = _hist256_index(g2)
    p1 = x1 / (m1 * n1)
    p2 = x2 / (m1 * n1)
    mask = (p1 != 0.0) & (p2 != 0.0)
    return float(np.sum(p1[mask] * np.log2(p1[mask] / p2[mask])))


def _cross_entropy_single(img1: Array, img2: Array, fused: Array) -> float:
    return (_ce_plane(img1, fused) + _ce_plane(img2, fused)) / 2.0


def _entropy_plane(_img1: Array, _img2: Array, fused: Array) -> float:
    h1 = _as_float64(fused)
    m, n = h1.shape
    x = _hist256_floor(h1)
    p = x / (m * n)
    nz = p != 0.0
    return float(-np.sum(p[nz] * np.log2(p[nz])))


def _mutinf_pair(a: Array, b: Array) -> float:
    a = _as_float64(a)
    b = _as_float64(b)
    m = min(a.shape[0], b.shape[0])
    n = min(a.shape[1], b.shape[1])
    a = a[:m, :n]
    b = b[:m, :n]

    a_min, a_max = float(a.min()), float(a.max())
    if a_max != a_min:
        a = (a - a_min) / (a_max - a_min)
    else:
        a = np.zeros((m, n), dtype=np.float64)

    b_min, b_max = float(b.min()), float(b.max())
    if b_max - b_min:
        b = (b - b_min) / (b_max - b_min)
    else:
        b = np.zeros((m, n), dtype=np.float64)

    a_i = np.asarray(np.array(a * 255.0, dtype=np.int16), dtype=np.float64) + 1.0
    b_i = np.asarray(np.array(b * 255.0, dtype=np.int16), dtype=np.float64) + 1.0
    a_idx = np.clip(a_i.astype(np.int64), 1, 256) - 1
    b_idx = np.clip(b_i.astype(np.int64), 1, 256) - 1

    hab = np.zeros((256, 256), dtype=np.float64)
    np.add.at(hab, (a_idx.ravel(), b_idx.ravel()), 1.0)
    ha = hab.sum(axis=1)
    hb = hab.sum(axis=0)

    p = hab / hab.sum()
    index = hab != 0
    hab_ent = float(np.sum(-p[index] * np.log(p[index])))

    p_a = ha / ha.sum()
    index_a = ha != 0
    ha_ent = float(np.sum(-p_a[index_a] * np.log(p_a[index_a])))

    p_b = hb / hb.sum()
    index_b = hb != 0
    hb_ent = float(np.sum(-p_b[index_b] * np.log(p_b[index_b])))

    return ha_ent + hb_ent - hab_ent


def _mutinf_single(img1: Array, img2: Array, fused: Array) -> float:
    return _mutinf_pair(img1, fused) + _mutinf_pair(img2, fused)


def _psnr_single(img1: Array, img2: Array, fused: Array) -> float:
    mes = (_nonstandard_mse(img1, fused) + _nonstandard_mse(img2, fused)) / 2.0
    return float(20.0 * np.log10(255.0 / np.sqrt(mes)))


def _rmse_single(img1: Array, img2: Array, fused: Array) -> float:
    return (_nonstandard_mse(img1, fused) + _nonstandard_mse(img2, fused)) / 2.0


def _variance_plane(_img1: Array, _img2: Array, fused: Array) -> float:
    f = _as_float64(fused)
    r, c = f.shape
    mu = float(f.mean())
    return float(np.sqrt(np.sum((f - mu) ** 2) / (r * c)))


def _ssim_pair(img1: Array, fused: Array) -> float:
    img1 = _as_float64(img1)
    fused = _as_float64(fused)
    w = _fspecial_gaussian(11, 1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    w = w / w.sum()

    ua = _filter2(w, img1, "valid")
    ub = _filter2(w, fused, "valid")
    ua_sq, ub_sq, ua_ub = ua * ua, ub * ub, ua * ub
    siga_sq = _filter2(w, img1 * img1, "valid") - ua_sq
    sigb_sq = _filter2(w, fused * fused, "valid") - ub_sq
    sigab = _filter2(w, img1 * fused, "valid") - ua_ub
    ssim_map = ((2 * ua_ub + c1) * (2 * sigab + c2)) / (
        (ua_sq + ub_sq + c1) * (siga_sq + sigb_sq + c2)
    )
    return float(ssim_map.mean())


def _ssim_single(img1: Array, img2: Array, fused: Array) -> float:
    return _ssim_pair(img1, fused) + _ssim_pair(img2, fused)


def _qabf_single(str_a: Array, str_b: Array, str_f: Array) -> float:
    tg, kg, dg = 0.9994, -15.0, 0.5
    ta, ka, da = 0.9879, -22.0, 0.8
    h1 = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
    h3 = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])

    def _prep(x: Array) -> Array:
        return 255.0 * _matlab_im2double(_as_float64(x))

    def _grad_angle(p: Array) -> tuple[Array, Array]:
        sax = signal.convolve2d(p, h3, mode="same", boundary="fill", fillvalue=0.0)
        say = signal.convolve2d(p, h1, mode="same", boundary="fill", fillvalue=0.0)
        g = np.sqrt(sax ** 2 + say ** 2)
        a = np.empty_like(sax)
        zero = sax == 0.0
        a[zero] = np.pi / 2.0
        a[~zero] = np.arctan(say[~zero] / sax[~zero])
        return g, a

    p_a, p_b, p_f = _prep(str_a), _prep(str_b), _prep(str_f)
    g_a, a_a = _grad_angle(p_a)
    g_b, a_b = _grad_angle(p_b)
    g_f, a_f = _grad_angle(p_f)

    def _q(g_src: Array, a_src: Array) -> Array:
        gaf = np.empty_like(g_src)
        greater = g_src > g_f
        equal = g_src == g_f
        lesser = ~(greater | equal)
        gaf[greater] = g_f[greater] / g_src[greater]
        gaf[equal] = g_f[equal]
        gaf[lesser] = g_src[lesser] / g_f[lesser]
        both0 = (g_src == 0.0) & (g_f == 0.0)
        gaf[both0] = 0.0
        aaf = 1.0 - np.abs(a_src - a_f) / (np.pi / 2.0)
        qg = tg / (1.0 + np.exp(kg * (gaf - dg)))
        qa = ta / (1.0 + np.exp(ka * (aaf - da)))
        return qg * qa

    qaf = _q(g_a, a_a)
    qbf = _q(g_b, a_b)
    return float(np.sum(qaf * g_a + qbf * g_b) / np.sum(g_a + g_b))


def _gaussian2d_fixed(_n1: int, _n2: int, sigma: float) -> Array:
    x, y = np.meshgrid(np.arange(-15, 16), np.arange(-15, 16))
    return np.exp(-(x * x + y * y) / (2.0 * sigma * sigma)) / (2.0 * np.pi * sigma * sigma)


def _contrast(g1: Array, g2: Array, im: Array) -> Array:
    return _filter2(g1, im, "same") / _filter2(g2, im, "same") - 1.0


def _qcb_single(im1: Array, im2: Array, fused: Array) -> float:
    im1 = _normalize1(_matlab_im2double(_as_float64(im1)))
    im2 = _normalize1(_matlab_im2double(_as_float64(im2)))
    fused = _normalize1(_matlab_im2double(_as_float64(fused)))

    f0, f1, a = 15.3870, 1.3456, 0.7622
    k, h, p, q, z = 1.0, 1.0, 3.0, 2.0, 0.0001
    hang, lie = im1.shape
    hh, ll = hang / 30.0, lie / 30.0
    u, v = _freqspace_meshgrid(hang, lie)
    r = np.sqrt((ll * u) ** 2 + (hh * v) ** 2)
    sd = np.exp(-(r / f0) ** 2) - a * np.exp(-(r / f1) ** 2)

    def _csf(im: Array) -> Array:
        ff = np.fft.fftshift(np.fft.fft2(im)) * sd
        return np.real(np.fft.ifft2(np.fft.ifftshift(ff)))

    fused1, fused2, ffused = _csf(im1), _csf(im2), _csf(fused)
    g1 = _gaussian2d_fixed(hang, lie, 2.0)
    g2 = _gaussian2d_fixed(hang, lie, 4.0)

    c1 = np.abs(_contrast(g1, g2, fused1))
    c1p = (k * (c1 ** p)) / (h * (c1 ** q) + z)
    c2 = np.abs(_contrast(g1, g2, fused2))
    c2p = (k * (c2 ** p)) / (h * (c2 ** q) + z)
    cf = np.abs(_contrast(g1, g2, ffused))
    cfp = (k * (cf ** p)) / (h * (cf ** q) + z)

    mask = (c1p < cfp).astype(np.float64)
    q1f = (c1p / cfp) * mask + (cfp / c1p) * (1.0 - mask)
    mask = (c2p < cfp).astype(np.float64)
    q2f = (c2p / cfp) * mask + (cfp / c2p) * (1.0 - mask)

    denom = c1p * c1p + c2p * c2p
    ramda1 = (c1p * c1p) / denom
    ramda2 = (c2p * c2p) / denom
    return float(np.mean(ramda1 * q1f + ramda2 * q2f))


def _qcv_single(im1: Array, im2: Array, fused: Array) -> float:
    im1 = _normalize1(_as_float64(im1))
    im2 = _normalize1(_as_float64(im2))
    fused = _normalize1(_as_float64(fused))

    alpha = 5.0
    window_size = 16
    flt1 = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    flt2 = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])

    def _edge_mag(im: Array) -> Array:
        gx = _filter2(flt1, im, "same")
        gy = _filter2(flt2, im, "same")
        return np.sqrt(gx * gx + gy * gy)

    ramda1 = _blkproc_sum_pow(_edge_mag(im1), window_size, alpha)
    ramda2 = _blkproc_sum_pow(_edge_mag(im2), window_size, alpha)

    hang, lie = im1.shape
    u, v = _freqspace_meshgrid(hang, lie)
    r = np.sqrt((lie / 8.0 * u) ** 2 + (hang / 8.0 * v) ** 2)
    theta_m = 2.6 * (0.0192 + 0.144 * r) * np.exp(-((0.144 * r) ** 1.1))

    def _filt_diff(diff: Array) -> Array:
        ff = np.fft.fft2(diff)
        return np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(ff) * theta_m)))

    d1 = _blkproc_mean_sq(_filt_diff(im1 - fused), window_size)
    d2 = _blkproc_mean_sq(_filt_diff(im2 - fused), window_size)
    return float(np.sum(ramda1 * d1 + ramda2 * d2) / np.sum(ramda1 + ramda2))


# ---------------------------------------------------------------------------
# Public metric functions (ir, vi, fused)
# ---------------------------------------------------------------------------

def metrics_cross_entropy(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_cross_entropy_single, ir, vi, fused)


def metrics_entropy(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_entropy_plane, ir, vi, fused)


def metrics_mutinf(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_mutinf_single, ir, vi, fused)


def metrics_psnr(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_psnr_single, ir, vi, fused)


def metrics_rmse(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_rmse_single, ir, vi, fused)


def metrics_variance(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_variance_plane, ir, vi, fused)


def metrics_avg_gradient(ir: Array, vi: Array, fused: Array) -> float:
    del ir, vi
    vals = []
    for band in _channels(fused):
        r, c = band.shape
        dzdx, dzdy = _matlab_gradient(band, 1.0, 1.0)
        s = np.sqrt((dzdx ** 2 + dzdy ** 2) / 2.0)
        vals.append(float(np.sum(s) / ((r - 1) * (c - 1))))
    return float(np.mean(vals))


def metrics_edge_intensity(ir: Array, vi: Array, fused: Array) -> float:
    del ir, vi
    fused = _as_float64(fused)
    w = _fspecial_sobel()
    planes = _channels(fused)
    g_all = []
    for band in planes:
        gx = _imfilter_replicate(band, w)
        gy = _imfilter_replicate(band, w.T)
        g_all.append(np.sqrt(gx * gx + gy * gy))
    return float(np.mean(np.stack(g_all, axis=-1)))


def metrics_spatial_frequency(ir: Array, vi: Array, fused: Array) -> float:
    """MATLAB ``[m,n]=size`` on HxWx3 → H×(W*C) Fortran layout."""
    del ir, vi
    fused = _as_float64(fused)
    if fused.ndim == 3 and fused.shape[-1] > 1:
        f = np.reshape(fused, (fused.shape[0], -1), order="F")
    else:
        f = fused[:, :, 0] if fused.ndim == 3 else fused
    m, n = f.shape
    rf = np.sum((f[:, 1:] - f[:, :-1]) ** 2) / (m * n)
    cf = np.sum((f[1:, :] - f[:-1, :]) ** 2) / (m * n)
    return float(np.sqrt(rf + cf))


def metrics_ssim(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_ssim_single, ir, vi, fused)


def metrics_qabf(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_qabf_single, ir, vi, fused)


def metrics_qcb(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_qcb_single, ir, vi, fused)


def metrics_qcv(ir: Array, vi: Array, fused: Array) -> float:
    return _mean_over_channels(_qcv_single, ir, vi, fused)


VIFB13_METRICS: Dict[str, MetricFn] = {
    "Cross_entropy": metrics_cross_entropy,
    "Entropy": metrics_entropy,
    "Mutinf": metrics_mutinf,
    "Psnr": metrics_psnr,
    "Avg_gradient": metrics_avg_gradient,
    "Edge_intensity": metrics_edge_intensity,
    "Qabf": metrics_qabf,
    "Variance": metrics_variance,
    "Spatial_frequency": metrics_spatial_frequency,
    "Rmse": metrics_rmse,
    "Ssim": metrics_ssim,
    "Qcb": metrics_qcb,
    "Qcv": metrics_qcv,
}

# Canonical sheet / workbook column order (matches Objective_Metrics.xlsx).
VIFB13_SHEET_NAMES: List[str] = list(VIFB13_METRICS.keys())


# ---------------------------------------------------------------------------
# VIFB-faithful image I/O (float64 0–255, keep RGB)
# ---------------------------------------------------------------------------


def to_vifb_float(arr: Array) -> Array:
    """``imread``-like array → float64 in 0–255, keeping HxW or HxWx3.

    VIFB metrics wrappers average over RGB channels; do not collapse to gray here.
    """
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.dtype == np.uint8:
        return a.astype(np.float64)
    a = a.astype(np.float64)
    if a.max() <= 1.0 + 1e-6:
        return a * 255.0
    return a


def load_vifb_image(path: PathLike) -> Array:
    """Load image as float64 0–255 (RGB HxWx3 or gray HxW), matching VIFB ``double(imread(...))``."""
    path = Path(path)
    with Image.open(path) as im:
        arr = np.array(im)
    return to_vifb_float(arr)


def find_image(folder: PathLike, stem: str) -> Path:
    """Resolve ``stem`` under ``folder`` with common image extensions."""
    folder = Path(folder)
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
        candidate = folder / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    matches = sorted(folder.glob(f"{stem}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No image for stem={stem!r} under {folder}")


__all__ = [
    "VIFB13_METRICS",
    "VIFB13_SHEET_NAMES",
    "to_vifb_float",
    "load_vifb_image",
    "find_image",
    "metrics_cross_entropy",
    "metrics_entropy",
    "metrics_mutinf",
    "metrics_psnr",
    "metrics_rmse",
    "metrics_variance",
    "metrics_avg_gradient",
    "metrics_edge_intensity",
    "metrics_spatial_frequency",
    "metrics_ssim",
    "metrics_qabf",
    "metrics_qcb",
    "metrics_qcv",
]
