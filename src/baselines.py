"""
Deterministic Guizar-Sicairos-style DFT phase-correlation baseline for Drift-Sense.

This baseline:
1. Resizes the reference template over the same nominal scale window used by Drift-Sense.
2. Optionally rotates the template over a bounded angle set.
3. Pads the normalized template into a canvas the same size as the search image.
4. Runs Fourier phase correlation to estimate translation.
5. Computes a deterministic phase-correlation confidence metric.

The baseline intentionally does NOT use:
- NMS peak logic,
- periodicity-aware tie-breaking,
- center-distance priors,
- ORB/RANSAC fallback.

This isolates the behavior of classical DFT registration.
"""

from typing import List, Dict, Optional, Tuple

import numpy as np
import cv2

from skimage.registration import phase_cross_correlation


def resize_reference(reference: np.ndarray, scale: float) -> np.ndarray:
    """
    Resize reference by scale factor.
    Uses INTER_AREA for downsampling, matching Drift-Sense behavior.
    """
    if reference is None or reference.size == 0:
        return np.array([], dtype=np.uint8)

    h, w = reference.shape[:2]
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    if scale < 1.0:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_CUBIC

    return cv2.resize(reference, (new_w, new_h), interpolation=interp)


def _normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Deterministic zero-mean unit-variance normalization.
    """
    arr = img.astype(np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))

    if std < 1e-6:
        return arr - mean

    return (arr - mean) / std


def _phase_correlation_surface(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """
    Computes the normalized cross-power spectrum inverse FFT surface.

    This is the raw phase-correlation surface used to compute confidence.
    """
    f_ref = np.fft.fft2(reference)
    f_mov = np.fft.fft2(moving)

    cross = f_ref * np.conj(f_mov)
    mag = np.abs(cross)

    cross_norm = np.divide(
        cross,
        mag,
        out=np.zeros_like(cross),
        where=mag > 1e-12
    )

    corr = np.real(np.fft.ifft2(cross_norm))
    return corr


def _phase_correlation_confidence(
    reference: np.ndarray,
    moving: np.ndarray,
    mask_radius: int = 20
) -> Tuple[float, float, float]:
    """
    Computes a deterministic confidence score from the phase-correlation surface.

    Returns:
        confidence: bounded-ish score in [0, 1], used for candidate selection.
        psr: peak-to-side-lobe ratio.
        peak_ratio: primary peak / strongest competing peak outside local mask.
    """
    corr = _phase_correlation_surface(reference, moving)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    if corr.size == 0:
        return 0.0, 0.0, 1.0

    peak_idx = int(np.argmax(corr))
    peak_y, peak_x = np.unravel_index(peak_idx, corr.shape)
    peak_val = float(corr[peak_y, peak_x])

    if peak_val <= 0.0:
        return 0.0, 0.0, 1.0

    h, w = corr.shape

    y0 = max(0, peak_y - mask_radius)
    y1 = min(h, peak_y + mask_radius + 1)
    x0 = max(0, peak_x - mask_radius)
    x1 = min(w, peak_x + mask_radius + 1)

    side = corr.copy()
    side[y0:y1, x0:x1] = np.nan

    if np.all(np.isnan(side)):
        psr = max(0.0, peak_val)
        peak_ratio = 100.0
    else:
        side_mean = float(np.nanmean(side))
        side_std = float(np.nanstd(side))

        psr = max(0.0, (peak_val - side_mean) / (side_std + 1e-8))

        second_peak = float(np.nanmax(side))

        if second_peak > 1e-8 and peak_val > 0.0:
            peak_ratio = float(peak_val / second_peak)
        else:
            peak_ratio = 100.0

    # Ambiguity penalty:
    # If a competing peak is almost as strong, peak_ratio ~ 1 and confidence collapses.
    peak_ratio = max(1.0, float(peak_ratio))
    ambiguity_factor = 1.0 - (1.0 / peak_ratio)

    # PSR factor:
    # A sharp peak relative to side lobes increases confidence.
    psr_factor = psr / (psr + 10.0)

    confidence = float(psr_factor * ambiguity_factor)
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return confidence, psr, peak_ratio


def _run_phase_cross_correlation(
    reference: np.ndarray,
    moving: np.ndarray,
    upsample_factor: int = 100
) -> Tuple[np.ndarray, Optional[float]]:
    """
    Version-robust wrapper around scikit-image's phase_cross_correlation.

    Returns:
        shift: NumPy array [dy, dx]
        error: optional error metric if available, otherwise None
    """
    try:
        # Older scikit-image versions
        out = phase_cross_correlation(
            reference,
            moving,
            upsample_factor=upsample_factor,
            return_error=True
        )
    except TypeError:
        # Newer scikit-image versions
        out = phase_cross_correlation(
            reference,
            moving,
            upsample_factor=upsample_factor
        )

    if isinstance(out, tuple):
        shift = np.asarray(out[0], dtype=float)

        if len(out) > 1 and out[1] is not None:
            try:
                error = float(out[1])
            except Exception:
                error = None
        else:
            error = None
    else:
        shift = np.asarray(out, dtype=float)
        error = None

    return shift, error


def dft_phase_correlation_baseline(
    search: np.ndarray,
    reference: np.ndarray,
    nominal_scale: float = 0.1,
    scale_multipliers: List[float] = None,
    angles: List[float] = None,
    upsample_factor: int = 100
) -> Optional[Dict]:
    """
    Guizar-Sicairos-style DFT phase-correlation baseline.

    Returns a dict containing:
        x_pred, y_pred, scale_selected, angle_selected,
        confidence, psr, peak_ratio, error_metric
    """
    if search is None or reference is None:
        return None

    if search.size == 0 or reference.size == 0:
        return None

    if scale_multipliers is None:
        scale_multipliers = [0.90, 0.95, 1.00, 1.05, 1.10]

    if angles is None:
        angles = [0.0]

    best_candidate = None
    best_confidence = -np.inf

    search_norm = _normalize_image(search)
    search_h, search_w = search.shape[:2]

    for m in scale_multipliers:
        s = nominal_scale * float(m)

        template = resize_reference(reference, s)

        if template.size == 0:
            continue

        for angle in angles:
            t = template

            if angle != 0.0:
                h_t, w_t = t.shape[:2]
                M = cv2.getRotationMatrix2D((w_t / 2.0, h_t / 2.0), float(angle), 1.0)
                t = cv2.warpAffine(
                    t,
                    M,
                    (w_t, h_t),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE
                )

            tmpl_h, tmpl_w = t.shape[:2]

            if tmpl_h <= 0 or tmpl_w <= 0:
                continue

            if tmpl_h > search_h or tmpl_w > search_w:
                continue

            # Normalize the template before placing it in the canvas.
            t_norm = _normalize_image(t)

            # Build same-size canvas with template centered.
            canvas = np.zeros((search_h, search_w), dtype=np.float32)

            y_offset = (search_h - tmpl_h) // 2
            x_offset = (search_w - tmpl_w) // 2

            canvas[y_offset:y_offset + tmpl_h, x_offset:x_offset + tmpl_w] = t_norm

            # Estimate shift using Guizar-Sicairos-style phase correlation.
            shift, error_metric = _run_phase_cross_correlation(
                search_norm,
                canvas,
                upsample_factor=upsample_factor
            )

            if shift.size != 2:
                continue

            # Canvas template center.
            center_y = y_offset + tmpl_h / 2.0
            center_x = x_offset + tmpl_w / 2.0

            # shift is expected as [dy, dx] needed to move canvas template toward search target.
            y_pred = center_y + float(shift[0])
            x_pred = center_x + float(shift[1])

            # Deterministic confidence from phase-correlation surface.
            confidence, psr, peak_ratio = _phase_correlation_confidence(
                search_norm,
                canvas,
                mask_radius=20
            )

            candidate = {
                "x_pred": float(x_pred),
                "y_pred": float(y_pred),
                "scale_selected": float(s),
                "angle_selected": float(angle),
                "confidence": float(confidence),
                "psr": float(psr),
                "peak_ratio": float(peak_ratio),
                "error_metric": float(error_metric) if error_metric is not None else float("nan"),
            }

            if confidence > best_confidence:
                best_confidence = confidence
                best_candidate = candidate

    return best_candidate