"""
Confidence calibration harness for Drift-Sense graceful-failure metric.

Runs the current Drift-Sense matcher over all synthetic test cases and saves:
- localization error
- raw NCC score
- new graceful-failure confidence
- peak_ratio
- PSR

Run:

    python run_confidence_calibration.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.matcher import locate_reference


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "synthetic"
RESULTS_DIR = ROOT / "results"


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


def main():
    gt_csv = DATA_DIR / "ground_truth.csv"

    if not gt_csv.exists():
        print("[ERROR] Missing ground_truth.csv")
        print("        Run: python generate_synthetic.py")
        sys.exit(1)

    df = pd.read_csv(gt_csv)

    records = []

    for idx, row in df.iterrows():
        case_id = row.get("id", idx)

        search_path = resolve_path(row["search_image"])
        reference_path = resolve_path(row["reference_image"])

        gt_x = float(row["true_x"])
        gt_y = float(row["true_y"])

        x_pred, y_pred, raw_score, details = locate_reference(
            str(search_path),
            str(reference_path),
            return_details=True
        )

        error_px = float(np.hypot(x_pred - gt_x, y_pred - gt_y))

        confidence = float(details.get("confidence", raw_score))
        peak_ratio = float(details.get("peak_ratio", float("nan")))
        psr = float(details.get("psr", float("nan")))

        records.append(
            {
                "id": case_id,
                "difficulty": row.get("difficulty", "unknown"),
                "scale": row.get("scale", float("nan")),
                "rotation_deg": row.get("rotation_deg", float("nan")),
                "noise_sigma": row.get("noise_sigma", float("nan")),
                "gamma": row.get("gamma", float("nan")),
                "error_px": error_px,
                "raw_score": float(raw_score),
                "confidence": confidence,
                "peak_ratio": peak_ratio,
                "psr": psr,
                "pass_0_5px": int(error_px <= 0.5),
                "pass_1px": int(error_px <= 1.0),
                "pass_2px": int(error_px <= 2.0),
            }
        )

        print(
            f"[{case_id:>3}] error={error_px:8.3f}px | "
            f"raw={raw_score:6.4f} | conf={confidence:6.4f} | "
            f"ratio={peak_ratio:8.3f} | psr={psr:8.3f} | "
            f"{row.get('difficulty', 'unknown')}"
        )

    out = pd.DataFrame(records)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "confidence_calibration.csv"
    out.to_csv(out_path, index=False)

    print("\n=== Summary ===")
    print(f"Saved calibration table to {out_path}")
    print(f"Mean error:        {out['error_px'].mean():.4f}px")
    print(f"Median error:      {out['error_px'].median():.4f}px")
    print(f"Max error:         {out['error_px'].max():.4f}px")
    print(f"Pass @ 0.5px:      {out['pass_0_5px'].mean() * 100:.2f}%")
    print(f"Pass @ 1px:        {out['pass_1px'].mean() * 100:.2f}%")
    print(f"Pass @ 2px:        {out['pass_2px'].mean() * 100:.2f}%")

    print("\n=== Easy vs hard ===")
    if "difficulty" in out.columns:
        print(out.groupby("difficulty")["error_px"].agg(["mean", "median", "max"]))

    print("\n=== Confidence correlation with error ===")
    if len(out) > 2:
        corr_conf = out["confidence"].corr(out["error_px"])
        corr_raw = out["raw_score"].corr(out["error_px"])
        print(f"Correlation(error, confidence): {corr_conf:.4f}")
        print(f"Correlation(error, raw_score):  {corr_raw:.4f}")

    print("\n=== Provisional reject-threshold suggestion ===")
    tolerance = 1.0
    bad = out[out["error_px"] > tolerance]

    if len(bad) == 0:
        print(f"No cases with error > {tolerance}px. No reject threshold required on this dataset.")
    else:
        suggested_threshold = float(np.clip(bad["confidence"].max() + 0.01, 0.0, 1.0))
        accepted = out[out["confidence"] >= suggested_threshold]
        rejected = out[out["confidence"] < suggested_threshold]

        print(f"Cases with error > {tolerance}px: {len(bad)}")
        print(f"Suggested conservative threshold: confidence >= {suggested_threshold:.4f}")
        print(f"Accepted cases: {len(accepted)}")
        print(f"Rejected cases: {len(rejected)}")

        if len(accepted) > 0:
            print(f"Accepted max error: {accepted['error_px'].max():.4f}px")

        if len(rejected) > 0:
            print(f"Rejected min error: {rejected['error_px'].min():.4f}px")


if __name__ == "__main__":
    main()