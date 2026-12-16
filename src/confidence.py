"""
Graceful-failure confidence metrics for deterministic NCC-based metrology.

This module computes a calibrated confidence score from an NCC correlation map.

The confidence is based on three factors:

1. Raw peak strength:
   The primary NCC peak value.

2. Peak-to-side-lobe ratio, PSR:
   Measures how sharp the primary peak is relative to the surrounding
   correlation background.

3. Peak ambiguity ratio:
   Compares the selected peak against the strongest competing peak outside
   a local exclusion window.

This is intentionally deterministic and does not use learned features.
"""

from typing import Dict, Tuple

import numpy as np


def ncc_peak_confidence(
    corr_map: np.ndarray,
    peak: Tuple[int, int],
    exclusion_radius: int = 10
) -> Dict:
    """
    Compute a graceful-failure confidence score for an NCC peak.

    Parameters
    ----------
    corr_map : np.ndarray
        2D NCC correlation surface, usually from cv2.matchTemplate with
        TM_CCOEFF_NORMED. Values are approximately in [-1, 1].

    peak : Tuple[int, int]
        Selected peak coordinate as (y, x) in the correlation map.
        This should be the integer peak location, not the subpixel location.

    exclusion_radius : int
        Radius around the selected peak that is excluded when searching for
        competing peaks. This prevents local side lobes from being treated
        as independent ambiguous matches.

    Returns
    -------
    Dict containing:
        confidence:
            Combined graceful-failure confidence in [0, 1].
        raw_peak:
            NCC value at selected peak.
        second_peak:
            Strongest competing NCC peak outside exclusion region.
        peak_ratio:
            raw_peak / second_peak, clipped to a minimum of 1.
        psr:
            Peak-to-side-lobe ratio.
        ambiguity_factor:
            Factor in [0, 1] that collapses when a competing peak is strong.
        psr_factor:
            Factor in [0, 1] representing peak sharpness.
    """
    corr = np.asarray(corr_map, dtype=np.float32)

    if corr.size == 0:
        return {
            "confidence": 0.0,
            "raw_peak": 0.0,
            "second_peak": 0.0,
            "peak_ratio": 1.0,
            "psr": 0.0,
            "ambiguity_factor": 0.0,
            "psr_factor": 0.0,
        }

    h, w = corr.shape

    py, px = peak
    py = int(np.clip(py, 0, h - 1))
    px = int(np.clip(px, 0, w - 1))

    raw_peak = float(corr[py, px])

    # If the selected peak is non-positive, treat as no confident match.
    if raw_peak <= 0.0:
        return {
            "confidence": 0.0,
            "raw_peak": raw_peak,
            "second_peak": float(np.max(corr)),
            "peak_ratio": 1.0,
            "psr": 0.0,
            "ambiguity_factor": 0.0,
            "psr_factor": 0.0,
        }

    # Exclude a local window around the selected peak.
    y0 = max(0, py - exclusion_radius)
    y1 = min(h, py + exclusion_radius + 1)
    x0 = max(0, px - exclusion_radius)
    x1 = min(w, px + exclusion_radius + 1)

    side = corr.copy()
    side[y0:y1, x0:x1] = np.nan

    if np.all(np.isnan(side)):
        second_peak = -1.0
        side_mean = 0.0
        side_std = 1.0
    else:
        second_peak = float(np.nanmax(side))
        side_mean = float(np.nanmean(side))
        side_std = float(np.nanstd(side))

    # Peak-to-side-lobe ratio.
    psr = max(0.0, (raw_peak - side_mean) / (side_std + 1e-8))

    # Peak ambiguity ratio.
    # If a competing peak is stronger than the selected peak, ratio < 1,
    # which we clip to 1.0, causing ambiguity_factor to collapse to zero.
    if second_peak > 1e-8:
        peak_ratio = raw_peak / second_peak
    else:
        peak_ratio = 100.0

    peak_ratio = float(np.clip(peak_ratio, 1.0, 1e6))

    # Ambiguity factor:
    # peak_ratio = 1.0 -> ambiguous, factor = 0.0
    # peak_ratio = 2.0 -> factor = 0.5
    # peak_ratio = 10.0 -> factor = 0.9
    ambiguity_factor = 1.0 - (1.0 / peak_ratio)

    # PSR factor:
    # A sharp peak relative to side lobes increases confidence.
    psr_factor = psr / (psr + 5.0)

    # Raw NCC quality factor.
    raw_factor = float(np.clip(raw_peak, 0.0, 1.0))

    confidence = raw_factor * ambiguity_factor * psr_factor
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return {
        "confidence": confidence,
        "raw_peak": raw_peak,
        "second_peak": second_peak,
        "peak_ratio": peak_ratio,
        "psr": psr,
        "ambiguity_factor": ambiguity_factor,
        "psr_factor": psr_factor,
    }