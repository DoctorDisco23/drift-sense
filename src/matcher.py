"""
Drift-Sense deterministic matcher.

This module implements the deterministic, zero-shot wafer-alignment pipeline:

1. Adaptive preprocessing.
2. Multi-scale normalized cross-correlation search.
3. NMS-style peak extraction.
4. Periodicity-aware candidate tie-breaking.
5. Quadratic subpixel refinement.
6. Optional ORB/RANSAC geometric fallback.
7. Graceful-failure confidence scoring.

Public API:
    locate_reference(search_image, reference_image, scale=0.1, multi_scale=True,
                     use_preprocessing=True, refine_subpixel_flag=True, return_details=False)

where search_image/reference_image may be file paths or NumPy arrays.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import cv2


# ---------------------------------------------------------------------
# Optional external confidence module.
# If src/confidence.py exists, use it. Otherwise use local fallback below.
# ---------------------------------------------------------------------
try:
    from src.confidence import ncc_peak_confidence as _external_ncc_peak_confidence
except Exception:
    _external_ncc_peak_confidence = None


# ---------------------------------------------------------------------
# Tunable deterministic constants.
# ---------------------------------------------------------------------
NOMINAL_SCALE = 0.10
SCALE_MULTIPLIERS = [0.90, 0.95, 1.00, 1.05, 1.10]

ROTATION_REFINE_ANGLES = [-2.0, -1.0, 1.0, 2.0]
ROTATION_TRIGGER_SCORE = 0.75

FALLBACK_RAW_SCORE_THRESHOLD = 0.40
GRACEFUL_CONFIDENCE_THRESHOLD = 0.20

PEAK_NEIGHBORHOOD_TOL = 0.05
CENTER_TIE_SCORE_TOL = 0.03
SCALE_COMPARE_SCORE_TOL = 0.02
CONFIDENCE_COMPARE_TOL = 0.05


def _set_deterministic_rng() -> None:
    """
    Best-effort deterministic OpenCV RNG.
    Useful for ORB/RANSAC reproducibility.
    """
    try:
        cv2.setRNGSeed(42)
    except Exception:
        pass


# ---------------------------------------------------------------------
# Local fallback confidence implementation.
# This mirrors src/confidence.py so matcher.py remains robust.
# ---------------------------------------------------------------------
def _local_ncc_peak_confidence(
    corr_map: np.ndarray,
    peak: Tuple[int, int],
    exclusion_radius: int = 10
) -> Dict:
    """
    Local implementation of graceful-failure confidence for an NCC peak.
    """
    corr = np.asarray(corr_map, dtype=np.float32)
    corr = np.nan_to_num(corr, nan=-1.0, posinf=1.0, neginf=-1.0)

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

    psr = max(0.0, (raw_peak - side_mean) / (side_std + 1e-8))

    if second_peak > 1e-8:
        peak_ratio = raw_peak / second_peak
    else:
        peak_ratio = 100.0

    peak_ratio = float(np.clip(peak_ratio, 1.0, 1e6))
    ambiguity_factor = 1.0 - (1.0 / peak_ratio)
    psr_factor = psr / (psr + 5.0)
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


def _ncc_peak_confidence(
    corr_map: np.ndarray,
    peak: Tuple[int, int],
    exclusion_radius: int = 10
) -> Dict:
    """
    Confidence wrapper that prefers src/confidence.py if available.
    """
    if _external_ncc_peak_confidence is not None:
        try:
            out = _external_ncc_peak_confidence(
                corr_map,
                peak,
                exclusion_radius=exclusion_radius
            )

            required = {
                "confidence",
                "raw_peak",
                "second_peak",
                "peak_ratio",
                "psr",
                "ambiguity_factor",
                "psr_factor",
            }

            if isinstance(out, dict) and required.issubset(out.keys()):
                return out
        except Exception:
            pass

    return _local_ncc_peak_confidence(
        corr_map,
        peak,
        exclusion_radius=exclusion_radius
    )


# ---------------------------------------------------------------------
# Image loading and preprocessing.
# ---------------------------------------------------------------------
def _load_gray(image: Union[str, np.ndarray]) -> np.ndarray:
    """
    Load a grayscale image from a path or accept a NumPy array.
    """
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:
        img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Could not load image: {image}")

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img


def _as_uint8(img: np.ndarray) -> np.ndarray:
    """Raw-path conversion used when preprocessing is ablated off."""
    if img.dtype == np.uint8:
        return img
    arr = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
    return arr.astype(np.uint8)


def _preprocess(img: np.ndarray) -> np.ndarray:
    """
    Deterministic adaptive preprocessing.

    CLAHE improves local contrast for periodic semiconductor textures.
    Light Gaussian denoising reduces high-frequency detector noise.
    """
    if img.size == 0:
        raise ValueError("Empty image passed to preprocessing.")

    arr = img

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            if arr.size > 0:
                arr_min = float(np.min(arr))
                arr_max = float(np.max(arr))

                # If already approximately normalized to [0, 1].
                if arr_max <= 1.0 + 1e-6 and arr_min >= -1e-6:
                    arr = np.clip(arr * 255.0, 0, 255)
                else:
                    arr = cv2.normalize(
                        arr,
                        None,
                        alpha=0,
                        beta=255,
                        norm_type=cv2.NORM_MINMAX
                    )
        else:
            arr = cv2.normalize(
                arr,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX
            )

        arr = arr.astype(np.uint8)

    h, w = arr.shape[:2]

    tile_x = max(1, min(8, w // 4))
    tile_y = max(1, min(8, h // 4))

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(tile_x, tile_y)
    )

    arr = clahe.apply(arr)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)

    return arr


# ---------------------------------------------------------------------
# Template manipulation.
# ---------------------------------------------------------------------
def _resize_reference(reference: np.ndarray, scale: float) -> np.ndarray:
    """
    Resize the reference template by a deterministic scale factor.
    """
    if reference.size == 0:
        return np.array([], dtype=np.uint8)

    h, w = reference.shape[:2]

    new_h = max(8, int(round(h * float(scale))))
    new_w = max(8, int(round(w * float(scale))))

    if scale < 1.0:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_CUBIC

    return cv2.resize(reference, (new_w, new_h), interpolation=interpolation)


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate a template by a small deterministic angle.
    """
    if angle_deg == 0.0 or img.size == 0:
        return img

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)

    M = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)

    return cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


# ---------------------------------------------------------------------
# Peak extraction and candidate selection.
# ---------------------------------------------------------------------
def _extract_peak_candidates(
    corr_map: np.ndarray,
    template_shape: Tuple[int, int],
    search_shape: Tuple[int, int],
    max_peaks: int = 16
) -> List[Dict]:
    """
    Extract local NCC maxima and compute confidence for each candidate.
    """
    corr = np.asarray(corr_map, dtype=np.float32)
    corr = np.nan_to_num(corr, nan=-1.0, posinf=1.0, neginf=-1.0)

    if corr.size == 0:
        return []

    corr_h, corr_w = corr.shape
    tmpl_h, tmpl_w = template_shape
    search_h, search_w = search_shape

    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = cv2.dilate(corr, kernel)

    local_max = (corr == dilated)
    max_val = float(np.max(corr))

    threshold = max_val - PEAK_NEIGHBORHOOD_TOL
    mask = local_max & (corr >= threshold)

    ys, xs = np.where(mask)

    if len(ys) == 0:
        max_idx = int(np.argmax(corr))
        ys = np.array([max_idx // corr_w], dtype=int)
        xs = np.array([max_idx % corr_w], dtype=int)

    scores = corr[ys, xs]
    order = np.argsort(-scores)[:max_peaks]

    search_center_x = (search_w - 1) / 2.0
    search_center_y = (search_h - 1) / 2.0
    norm_radius = max(1.0, 0.5 * float(min(search_h, search_w)))

    candidates = []

    for idx in order:
        top_x = int(xs[idx])
        top_y = int(ys[idx])
        score = float(corr[top_y, top_x])

        center_x = top_x + tmpl_w / 2.0
        center_y = top_y + tmpl_h / 2.0

        center_dist = float(
            np.hypot(center_x - search_center_x, center_y - search_center_y)
        )

        center_dist_norm = center_dist / norm_radius

        conf = _ncc_peak_confidence(
            corr,
            (top_y, top_x),
            exclusion_radius=10
        )

        candidates.append(
            {
                "top_x": top_x,
                "top_y": top_y,
                "x": float(center_x),
                "y": float(center_y),
                "score": score,
                "raw_peak": conf["raw_peak"],
                "second_peak": conf["second_peak"],
                "peak_ratio": conf["peak_ratio"],
                "psr": conf["psr"],
                "confidence": conf["confidence"],
                "center_dist": center_dist,
                "center_dist_norm": center_dist_norm,
            }
        )

    return candidates


def _choose_best_peak(candidates: List[Dict]) -> Optional[Dict]:
    """
    Choose the best peak from a single NCC map.
    """
    if not candidates:
        return None

    best_score = max(float(c["score"]) for c in candidates)

    ambiguous = [
        c for c in candidates
        if float(c["score"]) >= best_score - CENTER_TIE_SCORE_TOL
    ]

    if not ambiguous:
        ambiguous = candidates

    ambiguous.sort(
        key=lambda c: (
            -float(c["confidence"]),
            float(c["center_dist"]),
            -float(c["score"]),
        )
    )

    chosen = dict(ambiguous[0])
    chosen["periodic_candidates"] = len(ambiguous)
    chosen["periodicity_detected"] = len(ambiguous) > 1

    return chosen


def _better_candidate(candidate: Dict, best: Optional[Dict]) -> bool:
    """
    Compare candidates across scales and rotations.
    """
    if best is None:
        return True

    cand_score = float(candidate.get("score", -np.inf))
    best_score = float(best.get("score", -np.inf))

    cand_conf = float(np.nan_to_num(candidate.get("confidence", 0.0)))
    best_conf = float(np.nan_to_num(best.get("confidence", 0.0)))

    cand_periodic = int(candidate.get("periodic_candidates", 1))
    best_periodic = int(best.get("periodic_candidates", 1))

    cand_dist = float(candidate.get("center_dist", np.inf))
    best_dist = float(best.get("center_dist", np.inf))

    if cand_score > best_score + SCALE_COMPARE_SCORE_TOL:
        return True

    if cand_score < best_score - SCALE_COMPARE_SCORE_TOL:
        return False

    if cand_conf > best_conf + CONFIDENCE_COMPARE_TOL:
        return True

    if cand_conf < best_conf - CONFIDENCE_COMPARE_TOL:
        return False

    if cand_periodic < best_periodic:
        return True

    if cand_periodic > best_periodic:
        return False

    return cand_dist < best_dist


# ---------------------------------------------------------------------
# Subpixel refinement.
# ---------------------------------------------------------------------
def _refine_subpixel(
    corr_map: np.ndarray,
    top_x: int,
    top_y: int
) -> Tuple[float, float]:
    """
    Quadratic 1D subpixel refinement around an integer NCC peak.
    """
    corr = np.asarray(corr_map, dtype=np.float32)
    h, w = corr.shape

    x = float(top_x)
    y = float(top_y)

    if 0 < top_x < w - 1:
        f_l = float(corr[top_y, top_x - 1])
        f_c = float(corr[top_y, top_x])
        f_r = float(corr[top_y, top_x + 1])

        denom = 2.0 * (f_l + f_r - 2.0 * f_c)

        if abs(denom) > 1e-8:
            dx = (f_l - f_r) / denom
            x += float(np.clip(dx, -0.5, 0.5))

    if 0 < top_y < h - 1:
        f_u = float(corr[top_y - 1, top_x])
        f_c = float(corr[top_y, top_x])
        f_d = float(corr[top_y + 1, top_x])

        denom = 2.0 * (f_u + f_d - 2.0 * f_c)

        if abs(denom) > 1e-8:
            dy = (f_u - f_d) / denom
            y += float(np.clip(dy, -0.5, 0.5))

    return x, y


def _local_reverify(
    search: np.ndarray,
    template: np.ndarray,
    center_x: float,
    center_y: float
) -> Optional[Dict]:
    """
    High-resolution local re-verification around the selected candidate.
    """
    search_h, search_w = search.shape[:2]
    tmpl_h, tmpl_w = template.shape[:2]

    if tmpl_h >= search_h or tmpl_w >= search_w:
        return None

    max_margin_x = (search_w - tmpl_w) // 2
    max_margin_y = (search_h - tmpl_h) // 2
    max_margin = min(max_margin_x, max_margin_y, 64)

    if max_margin < 4:
        return None

    margin = max(4, min(max_margin, int(max(tmpl_h, tmpl_w) * 0.25)))

    crop_w = tmpl_w + 2 * margin
    crop_h = tmpl_h + 2 * margin

    if crop_w > search_w or crop_h > search_h:
        return None

    crop_x = int(round(center_x - crop_w / 2.0))
    crop_y = int(round(center_y - crop_h / 2.0))

    crop_x = int(np.clip(crop_x, 0, search_w - crop_w))
    crop_y = int(np.clip(crop_y, 0, search_h - crop_h))

    crop = search[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]

    if crop.shape[0] < tmpl_h or crop.shape[1] < tmpl_w:
        return None

    corr = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)

    _, max_val, _, max_loc = cv2.minMaxLoc(corr)

    local_top_x = int(max_loc[0])
    local_top_y = int(max_loc[1])

    refined_local_x, refined_local_y = _refine_subpixel(
        corr,
        local_top_x,
        local_top_y
    )

    return {
        "top_x": float(crop_x + refined_local_x),
        "top_y": float(crop_y + refined_local_y),
        "score": float(max_val),
    }


# ---------------------------------------------------------------------
# ORB/RANSAC fallback.
# ---------------------------------------------------------------------
def _orb_ransac_fallback(
    search: np.ndarray,
    template: np.ndarray,
    center_hint: Tuple[float, float]
) -> Optional[Tuple[float, float, int]]:
    """
    Deterministic geometric fallback using ORB + RANSAC.
    """
    if search.size == 0 or template.size == 0:
        return None

    _set_deterministic_rng()

    tmpl_h, tmpl_w = template.shape[:2]
    search_h, search_w = search.shape[:2]

    cx, cy = center_hint

    roi_w = min(search_w, max(tmpl_w * 3, int(max(tmpl_w, tmpl_h) * 4)))
    roi_h = min(search_h, max(tmpl_h * 3, int(max(tmpl_w, tmpl_h) * 4)))

    if roi_w < tmpl_w or roi_h < tmpl_h:
        return None

    roi_x = int(np.clip(cx - roi_w / 2.0, 0, search_w - roi_w))
    roi_y = int(np.clip(cy - roi_h / 2.0, 0, search_h - roi_h))

    roi = search[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]

    if roi.size == 0:
        return None

    orb = cv2.ORB_create(nfeatures=3000)

    kp1, des1 = orb.detectAndCompute(template, None)
    kp2, des2 = orb.detectAndCompute(roi, None)

    if des1 is None or des2 is None:
        return None

    if len(kp1) < 10 or len(kp2) < 10:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    try:
        raw_matches = bf.knnMatch(des1, des2, k=2)
    except Exception:
        return None

    good = []

    for match_pair in raw_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
        elif len(match_pair) == 1:
            good.append(match_pair[0])

    if len(good) < 12:
        return None

    src_pts = np.float32(
        [kp1[m.queryIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    dst_pts = np.float32(
        [kp2[m.trainIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    try:
        M, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            3.0
        )
    except Exception:
        return None

    if M is None or mask is None:
        return None

    inliers = int(np.sum(mask))

    if inliers < 10:
        return None

    corners = np.float32(
        [
            [0, 0],
            [tmpl_w, 0],
            [tmpl_w, tmpl_h],
            [0, tmpl_h],
        ]
    ).reshape(-1, 1, 2)

    try:
        transformed = cv2.perspectiveTransform(corners, M)
    except Exception:
        return None

    local_center_x = float(np.mean(transformed[:, 0, 0]))
    local_center_y = float(np.mean(transformed[:, 0, 1]))

    if not np.isfinite(local_center_x) or not np.isfinite(local_center_y):
        return None

    if local_center_x < 0 or local_center_x >= roi_w:
        return None

    if local_center_y < 0 or local_center_y >= roi_h:
        return None

    global_x = float(roi_x + local_center_x)
    global_y = float(roi_y + local_center_y)

    jump = float(np.hypot(global_x - cx, global_y - cy))

    if jump > max(search_h, search_w) / 3.0:
        return None

    return global_x, global_y, inliers


# ---------------------------------------------------------------------
# Main public API.
# ---------------------------------------------------------------------
def locate_reference(
    search_image: Union[str, np.ndarray],
    reference_image: Union[str, np.ndarray],
    scale: float = NOMINAL_SCALE,
    multi_scale: bool = True,
    use_preprocessing: bool = True,
    refine_subpixel_flag: bool = True,
    return_details: bool = False
):
    """
    Locate the reference pattern inside the search image.
    """
    start_time = time.perf_counter()
    _set_deterministic_rng()

    search_raw = _load_gray(search_image)
    reference_raw = _load_gray(reference_image)

    if use_preprocessing:
        search_proc = _preprocess(search_raw)
        reference_proc = _preprocess(reference_raw)
    else:
        search_proc = _as_uint8(search_raw)
        reference_proc = _as_uint8(reference_raw)

    search_h, search_w = search_proc.shape[:2]

    if search_h < 16 or search_w < 16:
        raise ValueError("Search image is too small.")

    if multi_scale:
        scales = [float(scale) * m for m in SCALE_MULTIPLIERS]
    else:
        scales = [float(scale)]

    def evaluate_angles(angles: List[float], best: Optional[Dict]) -> Optional[Dict]:
        for s in scales:
            template_base = _resize_reference(reference_proc, s)

            if template_base.size == 0:
                continue

            tmpl_h, tmpl_w = template_base.shape[:2]

            if tmpl_h >= search_h or tmpl_w >= search_w:
                continue

            for angle in angles:
                template = _rotate_image(template_base, angle)

                if template.size == 0:
                    continue

                tmpl_h, tmpl_w = template.shape[:2]

                if tmpl_h >= search_h or tmpl_w >= search_w:
                    continue

                corr = cv2.matchTemplate(
                    search_proc,
                    template,
                    cv2.TM_CCOEFF_NORMED
                )

                candidates = _extract_peak_candidates(
                    corr,
                    template.shape,
                    search_proc.shape
                )

                chosen = _choose_best_peak(candidates)

                if chosen is None:
                    continue

                chosen["scale"] = float(s)
                chosen["angle"] = float(angle)
                chosen["corr"] = corr
                chosen["template"] = template

                if _better_candidate(chosen, best):
                    best = chosen

        return best

    # First pass: nominal rotation only.
    best = evaluate_angles([0.0], None)

    # Conditional rotation refinement.
    if multi_scale:
        if best is None:
            best = evaluate_angles(ROTATION_REFINE_ANGLES, None)
        elif float(best["score"]) < ROTATION_TRIGGER_SCORE:
            best = evaluate_angles(ROTATION_REFINE_ANGLES, best)

    # Failure case: no valid NCC candidate.
    if best is None:
        x = float((search_w - 1) / 2.0)
        y = float((search_h - 1) / 2.0)
        score = 0.0

        details = {
            "status": "NO_MATCH",
            "method": "CENTER_PRIOR",
            "score": score,
            "raw_score": score,
            "confidence": 0.0,
            "peak_ratio": float("nan"),
            "psr": float("nan"),
            "second_peak": float("nan"),
            "scale_selected": float("nan"),
            "angle_selected": float("nan"),
            "periodic_candidates": 0,
            "periodicity_detected": False,
            "x_ncc": x,
            "y_ncc": y,
            "local_reverify_used": False,
            "local_score": float("nan"),
            "fallback_used": False,
            "fallback_inliers": 0,
            "runtime_ms": (time.perf_counter() - start_time) * 1000.0,
            # Legacy keys
            "selected_scale": float("nan"),
            "selected_angle": float("nan"),
            "subpixel_dx": 0.0,
            "subpixel_dy": 0.0,
            "periodicity": {"is_periodic": False, "competing_count": 0, "max_score": 0.0},
            "fitness_score": 0.0,
            "used_ai_fallback": False,
        }

        if return_details:
            return x, y, score, details

        return x, y, score

    # Best NCC candidate.
    x_ncc = float(best["x"])
    y_ncc = float(best["y"])

    final_score = float(best["score"])
    final_confidence = float(np.nan_to_num(best.get("confidence", 0.0)))

    local_used = False
    local_score = float("nan")

    if refine_subpixel_flag:
        local = _local_reverify(
            search_proc,
            best["template"],
            x_ncc,
            y_ncc
        )

        if local is not None and local["score"] >= final_score - 0.10:
            ref_top_x = float(local["top_x"])
            ref_top_y = float(local["top_y"])
            local_score = float(local["score"])
            local_used = True
        else:
            ref_top_x, ref_top_y = _refine_subpixel(
                best["corr"],
                int(best["top_x"]),
                int(best["top_y"])
            )
    else:
        ref_top_x = float(best["top_x"])
        ref_top_y = float(best["top_y"])

    tmpl_h, tmpl_w = best["template"].shape

    x = float(ref_top_x + tmpl_w / 2.0)
    y = float(ref_top_y + tmpl_h / 2.0)

    # Optional geometric fallback.
    fallback_used = False
    fallback_inliers = 0
    method = "NCC"

    if (
        final_score < FALLBACK_RAW_SCORE_THRESHOLD
        or final_confidence < GRACEFUL_CONFIDENCE_THRESHOLD
    ):
        fb = _orb_ransac_fallback(
            search_proc,
            best["template"],
            (x, y)
        )

        if fb is not None:
            fb_x, fb_y, fallback_inliers = fb
            x = float(fb_x)
            y = float(fb_y)
            fallback_used = True
            method = "ORB_RANSAC"

    # Status.
    if fallback_used:
        status = "FALLBACK"
    elif final_confidence < GRACEFUL_CONFIDENCE_THRESHOLD:
        status = "REVIEW"
    else:
        status = "OK"

    # Subpixel offsets for legacy details keys
    subpixel_dx = float(ref_top_x - int(best["top_x"]))
    subpixel_dy = float(ref_top_y - int(best["top_y"]))

    details = {
        "status": status,
        "method": method,
        "score": final_score,
        "raw_score": final_score,
        "confidence": final_confidence,
        "peak_ratio": float(best.get("peak_ratio", float("nan"))),
        "psr": float(best.get("psr", float("nan"))),
        "second_peak": float(best.get("second_peak", float("nan"))),
        "scale_selected": float(best.get("scale", float("nan"))),
        "angle_selected": float(best.get("angle", float("nan"))),
        "periodic_candidates": int(best.get("periodic_candidates", 1)),
        "periodicity_detected": bool(best.get("periodicity_detected", False)),
        "x_ncc": x_ncc,
        "y_ncc": y_ncc,
        "local_reverify_used": local_used,
        "local_score": local_score,
        "fallback_used": fallback_used,
        "fallback_inliers": fallback_inliers,
        "runtime_ms": (time.perf_counter() - start_time) * 1000.0,
        # Legacy keys
        "selected_scale": float(best.get("scale", scale)),
        "selected_angle": float(best.get("angle", 0.0)),
        "subpixel_dx": subpixel_dx,
        "subpixel_dy": subpixel_dy,
        "periodicity": {
            "is_periodic": bool(best.get("periodicity_detected", False)),
            "competing_count": int(best.get("periodic_candidates", 1)),
            "max_score": final_score,
        },
        "fitness_score": final_confidence,
        "used_ai_fallback": fallback_used,
    }

    if return_details:
        return x, y, final_score, details

    return x, y, final_score