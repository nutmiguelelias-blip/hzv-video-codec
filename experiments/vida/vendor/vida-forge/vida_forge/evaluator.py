"""Fidelidad respecto a una referencia y señales sin referencia. Véase docs/EVALUATOR.md."""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity


def _array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "fui" or not a.size or not np.isfinite(a).all():
        raise ValueError(f"{name}: se esperan números reales finitos")
    if a.min() < 0 or a.max() > 1:
        raise ValueError(f"{name}: fuera del intervalo [0,1]")
    return a.astype(np.float64, copy=False)


def _image(value, name):
    a = _array(value, name)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 7:
        raise ValueError(f"{name}: se espera RGB H×W×3 de al menos 7×7")
    return a


def _gray(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def _edge(y):
    return np.hypot(ndi.sobel(y, 0), ndi.sobel(y, 1)) / 4


def _contrast(y):
    # Desviación local. Evita ruido de redondeo en regiones constantes.
    var = ndi.uniform_filter(y*y, 7) - ndi.uniform_filter(y, 7)**2
    return np.sqrt(np.where(var > 1e-14, var, 0))


def _edge_shift(a, b):
    # Distancia simétrica a los bordes más cercanos, no correspondencia de objetos.
    if not a.any() or not b.any():
        return None
    if np.array_equal(a, b):
        return 0.0
    return float((ndi.distance_transform_edt(~b)[a].mean()
                  + ndi.distance_transform_edt(~a)[b].mean()) / 2)


def _nyquist(y):
    # Energía absoluta en la banda alta del muestreo actual.
    window = np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1]))
    spectrum = np.fft.fft2((y - y.mean()) * window)
    fy, fx = (np.abs(np.fft.fftfreq(n)) for n in y.shape)
    band = (fy[:, None] >= 0.4) | (fx >= 0.4)
    return float(np.sqrt(np.sum(np.abs(spectrum[band])**2)
                         / (y.size * np.sum(window**2))))


def _calibration(p, event):
    keep = p < 0.5
    # Diez intervalos, con el último cerrado en 1.
    idx = np.minimum((p.ravel() * 10).astype(int), 9)
    residual = p - event
    sums = np.bincount(idx, weights=residual.ravel(), minlength=10)
    return dict(coverage=float(keep.mean()),
                risk=float(event[keep].mean()) if keep.any() else None,
                ece=float(np.abs(sums).sum() / p.size),
                brier=float(np.mean(residual**2)))


def evaluate(reference, candidate, *, uncertainty=None, threshold=0.1):
    """Compara RGB registrados en [0,1]. uncertainty estima P(error RGB medio > threshold)."""
    ref = _image(reference, "reference")
    out = _image(candidate, "candidate")
    if ref.shape != out.shape:
        raise ValueError("reference y candidate deben tener la misma forma")
    if not isinstance(threshold, (float, int, np.floating, np.integer)) or not 0 <= threshold <= 1:
        raise ValueError("threshold debe estar en [0,1]")
    x, y = _gray(ref), _gray(out)
    diff = out - ref
    error = np.mean(np.abs(diff), axis=2)
    event = error > float(threshold)
    rmse = float(np.sqrt(np.mean(diff**2)))
    sx, sy = ndi.gaussian_filter(x, 1), ndi.gaussian_filter(y, 1)
    ex, ey = _edge(x), _edge(y)
    # Un halo posible rebasa el intervalo local cerca de un borde de referencia.
    low, high = ndi.minimum_filter(x, 7), ndi.maximum_filter(x, 7)
    overshoot = np.maximum(np.maximum(low - y, y - high), 0)
    residual = sy - sx
    maps = dict(
        error=error,
        chroma_error=np.mean(np.abs(diff - (y - x)[..., None]), axis=2),
        contrast_loss=np.maximum(_contrast(x) - _contrast(y), 0),
        hf_excess=np.maximum(np.abs(y - sy) - np.abs(x - sx), 0),
        scale_error=np.abs(residual - ndi.gaussian_filter(residual, np.sqrt(3))),
        edge_error=np.abs(ey - ex),
        halo_excess=overshoot * ((high - low) >= 0.1),
    )
    metrics = {k: float(v.mean()) for k, v in maps.items() if k != "error"}
    metrics.update(
        mae=float(error.mean()), rmse=rmse,
        exact=rmse == 0, psnr=-20 * math.log10(rmse) if rmse else None,
        ssim=float(structural_similarity(ref, out, channel_axis=2, data_range=1, win_size=7)),
        edge_shift_px=_edge_shift(ex >= 0.1, ey >= 0.1),
        near_nyquist=_nyquist(y), near_nyquist_ref=_nyquist(x),
        threshold=float(threshold), error_rate=float(event.mean()),
        coverage=None, risk=None, ece=None, brier=None,
    )
    if uncertainty is not None:
        p = _array(uncertainty, "uncertainty")
        if p.shape != x.shape:
            raise ValueError("uncertainty debe tener forma H×W")
        metrics.update(_calibration(p, event))
        maps["uncertainty"] = p.copy()
    return metrics, maps


def _repetition(y):
    # Correlación normalizada del detalle a separaciones concretas.
    best = np.zeros_like(y)
    peak = 0.0
    lag = None
    for axis in (0, 1):
        z = y if axis == 0 else y.T
        # Un borde recto constante en esta dirección no constituye una repetición.
        z = z - z.mean(axis=0, keepdims=True)
        for d in (2, 3, 4, 6, 8, 12, 16, 24, 32):
            if 2*d > len(z):
                break
            a, b = z[d:], z[:-d]
            energy = (np.sum(a*a) + np.sum(b*b)) / 2
            if energy < 1e-12 * a.size:
                continue
            corr = float(np.sum(a*b) / energy)
            if corr > peak:
                peak = corr
                lag = [d, 0] if axis == 0 else [0, d]
                best.fill(0)
                view = best if axis == 0 else best.T
                view[d:] = np.maximum(a*b, 0)
    return peak, lag, best


def diagnose(candidate):
    """Indicios descriptivos sin referencia. No certifican recuperación ni defectos."""
    y = _gray(_image(candidate, "candidate"))
    hh = np.abs(ndi.correlate(y, [[1., -1.], [-1., 1.]])) / 2
    smooth = ndi.gaussian_filter(y, 1)
    edge = _edge(y)
    # Bordes que conservan intensidad al suavizar pueden ser transiciones anchas.
    broad = np.minimum(_edge(smooth) / np.maximum(edge, 1e-8), 1)
    mask = edge >= 0.05
    repeat, lag, repeat_map = _repetition(y - smooth)
    reversal = np.zeros_like(y)
    for axis in (0, 1):
        v = y if axis == 0 else y.T
        r = reversal if axis == 0 else reversal.T
        g = np.diff(v, axis=0)
        opposite = (g[1:] * g[:-1]) < 0
        r[1:-1] = np.maximum(r[1:-1], opposite * np.minimum(np.abs(g[1:]), np.abs(g[:-1])))
    metrics = dict(
        noise_proxy=float(np.median(hh[1:, 1:]) / 0.67448975),
        blur_proxy=float(broad[mask].mean()) if mask.any() else None,
        repeat_proxy=repeat, repeat_lag_yx=lag,
        near_nyquist=_nyquist(y), halo_proxy=float(reversal.mean()),
    )
    maps = dict(noise_proxy=hh, blur_proxy=broad * mask,
                repeat_proxy=repeat_map, halo_proxy=reversal)
    return metrics, maps
