"""
Day-1 smoke test for Drift-Sense capstone upgrade.

This script:
1. Loads the first synthetic test case from data/synthetic/ground_truth.csv.
2. Runs clean Drift-Sense.
3. Runs clean DFT baseline.
4. Applies deterministic physical degradations to the search image.
5. Runs degraded Drift-Sense.
6. Runs degraded DFT baseline.
7. Prints localization errors against ground truth if available.

Run from repository root:

    python test_day1.py
"""

from pathlib import Path
import sys

import numpy as np
import cv2
import pandas as pd

from src.degradations import DegradationPipeline
from src.baselines import dft_phase_correlation_baseline
from src.matcher import locate_reference


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "synthetic"

# ---------------------------------------------------------------------
# Smoke-test degradation settings.
# These are intentionally moderate. You can make them harsher later.
# ---------------------------------------------------------------------
DOSE = 80.0              # Lower means noisier SEM-like shot noise
DEFOCUS_K = 3            # Gaussian defocus kernel size
MOTION_K = 5             # Linear motion blur kernel size
MOTION_ANGLE = 35.0      # Stage drift direction in degrees
JPEG_Q = 85              # JPEG transfer quality


def pick_column(df, candidates):
    """Return the first column name that exists in the dataframe."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def resolve_path(value):
    """
    Resolve an image path from ground_truth.csv.
    Handles relative paths stored in different common locations.
    """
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


def error_px(pred_x, pred_y, gt_x, gt_y):
    """Euclidean localization error in pixels."""
    if gt_x is None or gt_y is None:
        return float("nan")
    return float(np.hypot(pred_x - gt_x, pred_y - gt_y))


def print_baseline_result(name, result, gt_x, gt_y):
    """Safely print DFT baseline result."""
    if result is None:
        print(f"[{name}] FAILED: baseline returned None")
        return float("nan")

    e = error_px(result["x_pred"], result["y_pred"], gt_x, gt_y)
    print(
        f"[{name}] x={result['x_pred']:.3f}, y={result['y_pred']:.3f}, "
        f"scale={result['scale_selected']:.4f}, conf={result['confidence']:.4f}, "
        f"error={e:.3f}px"
    )
    return e


def main():
    gt_csv = DATA_DIR / "ground_truth.csv"

    if not gt_csv.exists():
        print("[ERROR] Missing data/synthetic/ground_truth.csv")
        print("        Run: python generate_synthetic.py")
        sys.exit(1)

    df = pd.read_csv(gt_csv)

    print(f"[INFO] Loaded {len(df)} rows from {gt_csv}")
    print("[INFO] CSV columns:", df.columns.tolist())

    # -----------------------------------------------------------------
    # Try to automatically detect column names.
    # If this fails, the script prints the column names so we can adapt.
    # -----------------------------------------------------------------
    search_col = pick_column(
        df,
        [
            "search_image",
            "search_path",
            "search",
            "search_file",
        ],
    )

    reference_col = pick_column(
        df,
        [
            "reference_image",
            "reference_path",
            "reference",
            "reference_file",
            "template_image",
        ],
    )

    x_col = pick_column(
        df,
        [
            "center_x",
            "gt_x",
            "x_true",
            "true_x",
            "target_x",
            "x",
        ],
    )

    y_col = pick_column(
        df,
        [
            "center_y",
            "gt_y",
            "y_true",
            "true_y",
            "target_y",
            "y",
        ],
    )

    if search_col is None or reference_col is None:
        print("[ERROR] Could not automatically find image path columns.")
        print("        Paste the printed CSV column names here and I will adapt the script.")
        sys.exit(1)

    row = df.iloc[0]

    search_path = resolve_path(row[search_col])
    reference_path = resolve_path(row[reference_col])

    search_img = cv2.imread(str(search_path), cv2.IMREAD_GRAYSCALE)
    reference_img = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)

    if search_img is None:
        raise RuntimeError(f"Could not read search image: {search_path}")

    if reference_img is None:
        raise RuntimeError(f"Could not read reference image: {reference_path}")

    gt_x = float(row[x_col]) if x_col is not None else None
    gt_y = float(row[y_col]) if y_col is not None else None

    print("\n=== Selected test case ===")
    print(f"Search image:    {search_path}")
    print(f"Reference image: {reference_path}")
    print(f"Ground truth:    x={gt_x}, y={gt_y}")

    # -----------------------------------------------------------------
    # 1. Clean Drift-Sense
    # -----------------------------------------------------------------
    print("\n=== Clean evaluation ===")

    ds_x, ds_y, ds_score, ds_details = locate_reference(
        str(search_path),
        str(reference_path),
        return_details=True,
    )

    ds_err = error_px(ds_x, ds_y, gt_x, gt_y)

    print(
        f"[Drift-Sense clean] x={ds_x:.3f}, y={ds_y:.3f}, "
        f"score={ds_score:.4f}, error={ds_err:.3f}px"
    )

    # -----------------------------------------------------------------
    # 2. Clean DFT baseline
    # -----------------------------------------------------------------
    base_clean = dft_phase_correlation_baseline(
        search_img,
        reference_img,
        nominal_scale=0.1,
        scale_multipliers=[0.90, 0.95, 1.00, 1.05, 1.10],
        angles=[0.0],
    )

    base_clean_err = print_baseline_result(
        "DFT baseline clean",
        base_clean,
        gt_x,
        gt_y,
    )

    # -----------------------------------------------------------------
    # 3. Apply deterministic physical degradations to search image
    # -----------------------------------------------------------------
    print("\n=== Degraded evaluation ===")

    degraded_search = DegradationPipeline.apply_sweep(
        search_img,
        dose=DOSE,
        defocus_k=DEFOCUS_K,
        motion_k=MOTION_K,
        motion_angle=MOTION_ANGLE,
        jpeg_q=JPEG_Q,
    )

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    degraded_path = results_dir / "smoke_degraded_search.png"
    cv2.imwrite(str(degraded_path), degraded_search)

    print(f"[INFO] Saved degraded search image to {degraded_path}")

    # -----------------------------------------------------------------
    # 4. Degraded Drift-Sense
    # -----------------------------------------------------------------
    ds_x_deg, ds_y_deg, ds_score_deg, ds_details_deg = locate_reference(
        str(degraded_path),
        str(reference_path),
        return_details=True,
    )

    ds_err_deg = error_px(ds_x_deg, ds_y_deg, gt_x, gt_y)

    print(
        f"[Drift-Sense degraded] x={ds_x_deg:.3f}, y={ds_y_deg:.3f}, "
        f"score={ds_score_deg:.4f}, error={ds_err_deg:.3f}px"
    )

    # -----------------------------------------------------------------
    # 5. Degraded DFT baseline
    # -----------------------------------------------------------------
    base_deg = dft_phase_correlation_baseline(
        degraded_search,
        reference_img,
        nominal_scale=0.1,
        scale_multipliers=[0.90, 0.95, 1.00, 1.05, 1.10],
        angles=[0.0],
    )

    base_deg_err = print_baseline_result(
        "DFT baseline degraded",
        base_deg,
        gt_x,
        gt_y,
    )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    print("\n=== Smoke test summary ===")
    print(f"Clean Drift-Sense error:      {ds_err:.3f}px")
    print(f"Clean DFT baseline error:     {base_clean_err:.3f}px")
    print(f"Degraded Drift-Sense error:   {ds_err_deg:.3f}px")
    print(f"Degraded DFT baseline error:  {base_deg_err:.3f}px")

    print("\nNext step: paste the console output here.")
    print("If there is a traceback, paste the full traceback.")


if __name__ == "__main__":
    main()