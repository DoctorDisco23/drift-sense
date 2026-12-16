"""
Drift-Sense robustness characterization sweep.

This script evaluates:
1. Drift-Sense
2. Guizar-Sicairos DFT baseline

across deterministic physical degradations:
- Poisson shot noise
- defocus blur
- motion blur
- JPEG compression
- gamma illumination
- small rotation

Run quick test:

    python run_degradation_sweep.py --quick

Run full sweep:

    python run_degradation_sweep.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

from src.degradations import DegradationPipeline
from src.baselines import dft_phase_correlation_baseline
from src.matcher import locate_reference


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "synthetic"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------
# Provisional acceptance threshold.
# This is not frozen yet. We will refine it after the degradation sweep.
# ---------------------------------------------------------------------
ACCEPT_CONF_THRESHOLD = 0.20

# ---------------------------------------------------------------------
# DFT subpixel upsampling factor.
# 50 is a good speed/accuracy compromise for the sweep.
# For final paper tables, you can increase to 100.
# ---------------------------------------------------------------------
DFT_UPSAMPLE_FACTOR = 50

SCALE_MULTIPLIERS = [0.90, 0.95, 1.00, 1.05, 1.10]


DEGRADATION_CONFIGS = [
    {
        "name": "clean",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "shot_noise_moderate",
        "dose": 80.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "shot_noise_heavy",
        "dose": 30.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "defocus_light",
        "dose": 0.0,
        "defocus_k": 3,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "defocus_heavy",
        "dose": 0.0,
        "defocus_k": 7,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "motion_light",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 5,
        "motion_angle": 35.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "motion_heavy",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 13,
        "motion_angle": 35.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "jpeg_80",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 80,
        "rotation": 0.0,
    },
    {
        "name": "jpeg_50",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 50,
        "rotation": 0.0,
    },
    {
        "name": "jpeg_20",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 20,
        "rotation": 0.0,
    },
    {
        "name": "gamma_bright",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 0.6,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "gamma_dark",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.6,
        "jpeg_q": 100,
        "rotation": 0.0,
    },
    {
        "name": "rotation_pos_2",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": 2.0,
    },
    {
        "name": "rotation_neg_2",
        "dose": 0.0,
        "defocus_k": 0,
        "motion_k": 0,
        "motion_angle": 0.0,
        "gamma": 1.0,
        "jpeg_q": 100,
        "rotation": -2.0,
    },
    {
        "name": "combined_severe",
        "dose": 30.0,
        "defocus_k": 5,
        "motion_k": 9,
        "motion_angle": 35.0,
        "gamma": 1.3,
        "jpeg_q": 30,
        "rotation": 0.0,
    },
]


def resolve_path(value):
    p = Path(str(value))

    if p.is_absolute() and p.exists():
        return p

    candidates = [
        ROOT / p,
        DATA_DIR / p,
        DATA_DIR / "images" / p,
        ROOT / "data" / p,
    ]

    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(f"Could not find image file: {value}")


def rotate_image_and_point(img, angle_deg, x, y):
    """
    Rotate image about its center and transform a ground-truth point
    using the same affine matrix.
    """
    if angle_deg == 0.0:
        return img, float(x), float(y)

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)

    M = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)

    rotated = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    nx = float(M[0, 0] * x + M[0, 1] * y + M[0, 2])
    ny = float(M[1, 0] * x + M[1, 1] * y + M[1, 2])

    return rotated, nx, ny


def apply_case_degradation(search_img, gt_x, gt_y, cfg):
    """
    Apply a degradation configuration to the search image.

    The reference image is intentionally kept clean because it represents
    a stored golden reference.
    """
    out = search_img.copy()
    gx = float(gt_x)
    gy = float(gt_y)

    rotation_deg = float(cfg.get("rotation", 0.0))

    if rotation_deg != 0.0:
        out, gx, gy = rotate_image_and_point(out, rotation_deg, gx, gy)

    out = DegradationPipeline.apply_sweep(
        out,
        dose=float(cfg.get("dose", 0.0)),
        defocus_k=int(cfg.get("defocus_k", 0)),
        motion_k=int(cfg.get("motion_k", 0)),
        motion_angle=float(cfg.get("motion_angle", 0.0)),
        gamma=float(cfg.get("gamma", 1.0)),
        jpeg_q=int(cfg.get("jpeg_q", 100)),
    )

    return out, gx, gy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the first 3 cases for fast debugging."
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=0,
        help="Run only the first N cases. 0 means all cases."
    )
    args = parser.parse_args()

    gt_csv = DATA_DIR / "ground_truth.csv"

    if not gt_csv.exists():
        print("[ERROR] Missing ground_truth.csv")
        print("        Run: python generate_synthetic.py")
        return

    df = pd.read_csv(gt_csv)

    if args.quick:
        df = df.head(3)
    elif args.cases > 0:
        df = df.head(args.cases)

    records = []

    total_runs = len(df) * len(DEGRADATION_CONFIGS)
    run_idx = 0

    start_all = time.perf_counter()

    for _, row in df.iterrows():
        case_id = row.get("id", "unknown")
        difficulty = row.get("difficulty", "unknown")

        search_path = resolve_path(row["search_image"])
        reference_path = resolve_path(row["reference_image"])

        search_img = cv2.imread(str(search_path), cv2.IMREAD_GRAYSCALE)
        reference_img = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)

        if search_img is None:
            raise RuntimeError(f"Could not read search image: {search_path}")

        if reference_img is None:
            raise RuntimeError(f"Could not read reference image: {reference_path}")

        gt_x = float(row["true_x"])
        gt_y = float(row["true_y"])

        for cfg in DEGRADATION_CONFIGS:
            run_idx += 1

            degraded_search, gx, gy = apply_case_degradation(
                search_img,
                gt_x,
                gt_y,
                cfg
            )

            print(
                f"[{run_idx:3d}/{total_runs}] "
                f"case={case_id} | {difficulty:4s} | {cfg['name']}"
            )

            # ---------------------------------------------------------
            # Drift-Sense
            # ---------------------------------------------------------
            ds_x, ds_y, ds_raw, ds_details = locate_reference(
                degraded_search,
                reference_img,
                return_details=True
            )

            ds_conf = float(ds_details.get("confidence", ds_raw))
            ds_err = float(np.hypot(ds_x - gx, ds_y - gy))

            records.append(
                {
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "degradation": cfg["name"],
                    "method": "drift_sense",
                    "x_pred": float(ds_x),
                    "y_pred": float(ds_y),
                    "x_true": float(gx),
                    "y_true": float(gy),
                    "error_px": ds_err,
                    "raw_score": float(ds_raw),
                    "confidence": ds_conf,
                    "accepted": int(ds_conf >= ACCEPT_CONF_THRESHOLD),
                    "status": ds_details.get("status", "UNKNOWN"),
                    "runtime_ms": float(ds_details.get("runtime_ms", float("nan"))),
                }
            )

            # ---------------------------------------------------------
            # Guizar-Sicairos DFT baseline
            # ---------------------------------------------------------
            rotation_deg = float(cfg.get("rotation", 0.0))

            if rotation_deg == 0.0:
                angles = [0.0]
            else:
                angles = [-2.0, -1.0, 0.0, 1.0, 2.0]

            t0 = time.perf_counter()

            base = dft_phase_correlation_baseline(
                degraded_search,
                reference_img,
                nominal_scale=0.1,
                scale_multipliers=SCALE_MULTIPLIERS,
                angles=angles,
                upsample_factor=DFT_UPSAMPLE_FACTOR
            )

            base_runtime_ms = (time.perf_counter() - t0) * 1000.0

            if base is None:
                records.append(
                    {
                        "case_id": case_id,
                        "difficulty": difficulty,
                        "degradation": cfg["name"],
                        "method": "dft_baseline",
                        "x_pred": float("nan"),
                        "y_pred": float("nan"),
                        "x_true": float(gx),
                        "y_true": float(gy),
                        "error_px": float("nan"),
                        "raw_score": float("nan"),
                        "confidence": float("nan"),
                        "accepted": 0,
                        "status": "FAILED",
                        "runtime_ms": base_runtime_ms,
                    }
                )
            else:
                bx = float(base["x_pred"])
                by = float(base["y_pred"])
                bconf = float(base["confidence"])
                base_err = float(np.hypot(bx - gx, by - gy))

                records.append(
                    {
                        "case_id": case_id,
                        "difficulty": difficulty,
                        "degradation": cfg["name"],
                        "method": "dft_baseline",
                        "x_pred": bx,
                        "y_pred": by,
                        "x_true": float(gx),
                        "y_true": float(gy),
                        "error_px": base_err,
                        "raw_score": float(base.get("error_metric", float("nan"))),
                        "confidence": bconf,
                        "accepted": int(bconf >= ACCEPT_CONF_THRESHOLD),
                        "status": "OK",
                        "runtime_ms": base_runtime_ms,
                    }
                )

    out = pd.DataFrame(records)

    out["pass_0_5px"] = (out["error_px"] <= 0.5).astype(int)
    out["pass_1_0px"] = (out["error_px"] <= 1.0).astype(int)
    out["pass_2_0px"] = (out["error_px"] <= 2.0).astype(int)
    out["catastrophic"] = (out["error_px"] > 10.0).astype(int)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "degradation_sweep.csv"
    out.to_csv(out_path, index=False)

    total_time_s = time.perf_counter() - start_all

    print("\n=== Saved results ===")
    print(f"Saved full sweep table to {out_path}")
    print(f"Total runtime: {total_time_s:.1f}s")

    # -----------------------------------------------------------------
    # Summary by method and degradation
    # -----------------------------------------------------------------
    for method in ["drift_sense", "dft_baseline"]:
        sub = out[out["method"] == method]

        if len(sub) == 0:
            continue

        print(f"\n=== Summary: {method} ===")

        grouped = sub.groupby("degradation").agg(
            mean_error=("error_px", "mean"),
            median_error=("error_px", "median"),
            max_error=("error_px", "max"),
            pass_0_5=("pass_0_5px", "mean"),
            pass_1_0=("pass_1_0px", "mean"),
            catastrophic=("catastrophic", "mean"),
            mean_runtime_ms=("runtime_ms", "mean"),
        )

        grouped["pass_0_5"] *= 100.0
        grouped["pass_1_0"] *= 100.0
        grouped["catastrophic"] *= 100.0

        print(grouped.round(3).to_string())

    # -----------------------------------------------------------------
    # Drift-Sense accepted/rejected summary
    # -----------------------------------------------------------------
    ds = out[out["method"] == "drift_sense"]

    accepted = ds[ds["accepted"] == 1]
    rejected = ds[ds["accepted"] == 0]

    print("\n=== Drift-Sense graceful-failure summary ===")
    print(f"Acceptance threshold: confidence >= {ACCEPT_CONF_THRESHOLD}")
    print(f"Accepted predictions: {len(accepted)}")
    print(f"Rejected predictions: {len(rejected)}")

    if len(accepted) > 0:
        print("\nAccepted predictions:")
        print(f"  Mean error:     {accepted['error_px'].mean():.4f}px")
        print(f"  Median error:   {accepted['error_px'].median():.4f}px")
        print(f"  Max error:      {accepted['error_px'].max():.4f}px")
        print(f"  Pass @ 0.5px:   {(accepted['pass_0_5px'].mean() * 100):.2f}%")
        print(f"  Pass @ 1.0px:   {(accepted['pass_1_0px'].mean() * 100):.2f}%")

    if len(rejected) > 0:
        print("\nRejected predictions:")
        print(f"  Mean error:     {rejected['error_px'].mean():.4f}px")
        print(f"  Median error:   {rejected['error_px'].median():.4f}px")
        print(f"  Max error:      {rejected['error_px'].max():.4f}px")


if __name__ == "__main__":
    main()