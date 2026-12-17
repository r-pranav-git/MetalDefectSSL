"""EAMSC-BS feature extraction (edge-aware multiscale curvature and B-spline).

The logic is copied unchanged from notebooks/paper/11_eamsc_bs_feature_extraction.ipynb
(cells 12 and 18), the notebook that produced the feature caches used in the manuscript.
Only formatting, docstrings and the ``eamsc_bs`` wrapper were added. Do not change the
numerical behaviour here: a change would silently break agreement with the published
results.

Feature layout (51 dimensions, in this order):
    B-spline contour descriptor     10  (ORIGINAL_NAMES)
    edge and gradient statistics     7  (EDGE_NAMES)
    multiscale curvature statistics 24  (8 statistics x smoothing multipliers 0.5, 1, 2)
    contour geometry statistics     10  (mean and max of 5 quantities)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import splev, splprep

CANNY_LOW, CANNY_HIGH = 40, 120
MAX_CONTOURS = 20
SCALES = [0.5, 1.0, 2.0]

ORIGINAL_NAMES = ['contour_count', 'total_length', 'largest_length', 'mean_length', 'total_area',
                  'mean_area', 'mean_abs_curvature', 'max_abs_curvature', 'curvature_std',
                  'mean_direction_change']
EDGE_NAMES = ['edge_density', 'edge_component_count', 'gradient_mean', 'gradient_std',
              'gradient_p90', 'mean_component_area', 'has_edge_component']
CURV_NAMES = ['mean', 'std', 'max', 'q25', 'q50', 'q75', 'energy', 'entropy']
GEOM_NAMES = ['compactness', 'circularity', 'aspect_ratio', 'normalized_perimeter', 'shape_complexity']

MULTISCALE_NAMES = [f'curv_s{s}_{n}' for s in SCALES for n in CURV_NAMES]
GEOMETRY_NAMES = [f'geom_mean_{n}' for n in GEOM_NAMES] + [f'geom_max_{n}' for n in GEOM_NAMES]
FEATURE_NAMES = (['bspline_' + n for n in ORIGINAL_NAMES] + ['edge_' + n for n in EDGE_NAMES]
                 + MULTISCALE_NAMES + GEOMETRY_NAMES)
GROUP_SLICES = {'bspline': slice(0, 10), 'edge': slice(10, 17),
                'multiscale': slice(17, 41), 'geometry': slice(41, 51)}


def dedupe_points(points):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) < 2:
        return p
    keep = np.ones(len(p), dtype=bool)
    keep[1:] = np.any(np.diff(p, axis=0) != 0, axis=1)
    return p[keep]


def fit_contour(contour, smoothing_multiplier=1.0, n_samples=100):
    """Fit a cubic smoothing spline to one contour and measure it; None if it cannot be fitted."""
    pts = dedupe_points(np.asarray(contour).reshape(-1, 2))
    if len(pts) < 10:
        return None
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]],
                         s=max(1.0, len(pts) * 0.05 * smoothing_multiplier), k=3, per=False)
        u = np.linspace(0, 1, n_samples)
        x, y = splev(u, tck, der=0)
        dx, dy = splev(u, tck, der=1)
        ddx, ddy = splev(u, tck, der=2)
        x, y, dx, dy, ddx, ddy = [np.asarray(a, float) for a in (x, y, dx, dy, ddx, ddy)]
        speed = np.hypot(dx, dy)
        curv = np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
        ok = np.isfinite(curv) & np.isfinite(speed)
        if ok.sum() < 3:
            return None
        ang = np.unwrap(np.arctan2(dy, dx))
        length = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
        area = float(abs(cv2.contourArea(pts.astype(np.float32).reshape(-1, 1, 2))))
        return dict(length=length, area=area, curv=curv[ok],
                    mean_curv=float(np.mean(curv[ok])), max_curv=float(np.max(curv[ok])),
                    curv_std=float(np.std(curv[ok])),
                    direction=float(np.mean(np.abs(np.diff(ang)))) if len(ang) > 1 else 0.)
    except Exception:
        return None


def gray_read(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f'Unreadable image: {path}')
    return im


def original_bspline(gray, clahe_clip=None):
    """10-D B-spline contour descriptor; the zero vector if no contour can be fitted."""
    g = gray.copy()
    if clahe_clip is not None:
        g = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8)).apply(g)
    blur = cv2.GaussianBlur(g, (3, 3), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    raw_count = len(contours)
    measurements = []
    for c in contours:
        m = fit_contour(c, 1.0)
        if m is not None:
            measurements.append(m)
    measurements.sort(key=lambda m: m['length'], reverse=True)
    chosen = measurements[:MAX_CONTOURS]
    if not chosen:
        return np.zeros(10, np.float32), {'raw_contours': raw_count, 'valid_contours': 0,
                                          'edge_density': float(np.mean(edges > 0))}
    L = np.array([m['length'] for m in chosen])
    A = np.array([m['area'] for m in chosen])
    feat = np.array([raw_count, L.sum(), L.max(), L.mean(), A.sum(), A.mean(),
                     np.mean([m['mean_curv'] for m in chosen]), max(m['max_curv'] for m in chosen),
                     np.mean([m['curv_std'] for m in chosen]),
                     np.mean([m['direction'] for m in chosen])], np.float32)
    return np.nan_to_num(feat, nan=0, posinf=0, neginf=0), {
        'raw_contours': raw_count, 'valid_contours': len(measurements),
        'edge_density': float(np.mean(edges > 0))}


def edge_features(gray):
    """7 edge and gradient statistics; defined for every image."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    e = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    n, lab, stats, cent = cv2.connectedComponentsWithStats((e > 0).astype(np.uint8), 8)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    return np.array([np.mean(e > 0), max(n - 1, 0), mag.mean(), mag.std(),
                     np.percentile(mag, 90), areas.mean() if len(areas) else 0.,
                     float(len(areas) > 0)], np.float32)


def curv_summary(k):
    k = np.asarray(k)
    k = k[np.isfinite(k)]
    if len(k) < 2:
        return np.zeros(8, np.float32)
    hist, _ = np.histogram(k, bins=16)
    p = hist[hist > 0].astype(float)
    p /= p.sum()
    ent = -np.sum(p * np.log2(p))
    return np.array([k.mean(), k.std(), k.max(), *np.quantile(k, [.25, .5, .75]),
                     np.mean(k * k), ent], np.float32)


def geom_features(contour, shape):
    p = dedupe_points(np.asarray(contour).reshape(-1, 2))
    if len(p) < 3:
        return np.zeros(5, np.float32)
    q = p.astype(np.float32).reshape(-1, 1, 2)
    area = abs(cv2.contourArea(q))
    per = cv2.arcLength(q, True)
    x, y, w, h = cv2.boundingRect(q)
    eps = 1e-12
    return np.nan_to_num([per * per / (4 * np.pi * area + eps), 4 * np.pi * area / (per * per + eps),
                          w / (h + eps), per / np.sqrt(shape[0] * shape[1]),
                          per / (2 * np.sqrt(np.pi * area + eps))],
                         nan=0, posinf=0, neginf=0).astype(np.float32)


def proposed_blocks(gray):
    """Edge (7), multiscale curvature (24) and geometry (10) groups, plus diagnostics."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    valid = []
    for c in contours:
        p = dedupe_points(c)
        if len(p) >= 10:
            m = fit_contour(p, 1.)
            if m is not None:
                valid.append((m['length'], p))
    valid.sort(key=lambda z: z[0], reverse=True)
    selected = valid[:MAX_CONTOURS]
    edge = edge_features(gray)
    multi = []
    for scale in SCALES:
        allk = []
        for _, p in selected:
            m = fit_contour(p, scale)
            if m is not None:
                allk.extend(m['curv'].tolist())
        multi.extend(curv_summary(allk).tolist())
    geom = [geom_features(p, gray.shape) for _, p in selected]
    if geom:
        ga = np.vstack(geom)
        geo = np.r_[ga.mean(axis=0), ga.max(axis=0)]
    else:
        geo = np.zeros(10)
    diag = {'raw_contours': len(contours), 'valid_contours': len(valid)}
    return edge, np.asarray(multi, np.float32), np.asarray(geo, np.float32), diag


def eamsc_bs(gray):
    """Full 51-D EAMSC-BS vector for one 8-bit grayscale image: [B-spline | edge | multiscale | geometry]."""
    b, _ = original_bspline(gray)
    e, m, g, _ = proposed_blocks(gray)
    return np.concatenate([b, e, m, g]).astype(np.float32)
