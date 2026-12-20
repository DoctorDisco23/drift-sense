# Drift-Sense v1.0.0

Drift-Sense is a frozen classical computer vision prototype for relocating a reference site in a larger search image. In wafer inspection, repeated layout features can produce several nearly equal correlation peaks, so a precise-looking coordinate can identify the wrong site. The experiments use synthetic SEM-style imagery with known centres. They do not establish accuracy on real SEM images or physical positioning accuracy.

## Method and output

The matcher takes a search image and a reference image as paths or arrays and returns a candidate centre in search-image pixels. It uses CLAHE and Gaussian smoothing, multi-scale normalized cross-correlation (NCC), non-maximum suppression and a centre-distance tie-break for similarly scored peaks. A local NCC check re-evaluates the selected neighbourhood, and parabolic interpolation along each axis refines the peak position. The matcher can try an ORB/RANSAC homography when the raw score is below 0.40 or the composite NCC confidence is below 0.20.

The composite confidence combines peak strength, separation from a competing peak and the peak-to-sidelobe ratio. The default three-value return contains the raw score as its third value. Request details for the composite confidence and status. `REVIEW`, `FALLBACK` and `NO_MATCH` can all return coordinates. The saved sweep accepted rows using the downstream rule `confidence >= 0.20`. That threshold was chosen with knowledge of the same sweep family and lacks independent calibration on unseen data.

## Quickstart

From the repository root, install in a Python environment with `python -m pip install -e .`. The checked-in workflow uses OpenCV, NumPy, pandas and scikit-image. It requires no model fitting, learned checkpoint, model-training corpus or GPU.

```python
from src.matcher import locate_reference

x, y, raw_score, details = locate_reference(
    search_image="data/synthetic/search_000.png",
    reference_image="data/synthetic/reference_000.png",
    return_details=True,
)
print(x, y, raw_score, details["status"], details["confidence"])
```

## Frozen results

The error is Euclidean distance from the labelled centre in search-image pixels.

| Protocol | Recorded result |
| --- | --- |
| 40-case synthetic baseline. `run_baseline.py` supplies the per-case ground-truth scale as a hint. | Median **0.068 px**, mean **1.708 px**. **31/40** within 0.5 px and **31/40** within 1.0 px. On 30 unique-texture cases, mean **0.060 px**, maximum **0.212 px**. |
| Nominal-scale degradation sweep. 40 synthetic cases across 15 conditions, including clean. | **450/600 accepted (75% coverage)**. Accepted mean **0.278 px**, maximum **3.712 px**. **383/450 (85.1%)** within 0.5 px, **423/450 (94.0%)** within 1.0 px. |
| Rejected rows in that sweep. | **150/600**. Mean **17.157 px**, with **63/150** within 1.0 px. |

The wrapped DFT phase-correlation baseline shares the nominal scale grid and uses different preprocessing and angle policies. It had lower mean error in eight of fifteen conditions, including the clean condition (0.145 vs 1.479 px). Drift-Sense had lower all-row means under the tested heavy shot noise (0.101 vs 25.176 px), heavy defocus (0.130 vs 120.198 px) and heavy motion blur (30.069 vs 171.872 px). Heavy motion blur remained difficult for both methods.

In the nominal-scale clean ablation, mean error was 1.479 px for the full pipeline, 96.286 px without multi-scale search, 56.047 px without preprocessing and 1.380 px without sub-pixel refinement. The aggregate ablation mean does not demonstrate a gain from refinement. The baseline's measured mean runtime was 1.72 s with a 6.09 s P95 in one recorded CPU environment.

## Reproduction and limitations

The frozen results are in [`results/`](results/), including the baseline metrics and per-case predictions, confidence calibration, degradation sweep and ablation. Run `python -B src/evaluate.py` to summarise saved predictions without running the matcher.

For regeneration, use a disposable checkout of [`v1.0.0`](https://github.com/DoctorDisco23/drift-sense/tree/v1.0.0). These commands can overwrite saved fixtures and evidence, including when the sweep uses `--quick`.

```sh
python generate_synthetic.py
python run_baseline.py
python run_ablation.py
python run_confidence_calibration.py
python run_degradation_sweep.py
```

The input generator is seeded. The sweep draws unseeded Poisson noise, timings are wall-clock measurements and dependency versions are lower-bounded. Use the saved results as the record of the reported runs. CI checks the scale-hinted baseline after regenerating the data. `test_day1.py` is a diagnostic smoke script that writes a PNG. The historical `test_demo.py` and `src/visualize.py` still use obsolete matcher keywords.

Periodic aliases, motion blur and the narrow scale and rotation search constrain the results. The synthetic data have no physical pixel calibration. Independent SEM data and a held-out evaluation of the threshold would be needed to assess field performance.

## Report and attribution

- [Drift-Sense v1.0 analytical report](https://doctordisco23.github.io/Drift-Sense_v1.0_Analytical_Report.pdf) covers the derivations, implementation, benchmark provenance and limitations.
- [Original hackathon submission and editable presentation](https://github.com/DoctorDisco23/drift-sense/tree/preservation/original-submission/docs) preserve the demonstration and its historical figures. Use the frozen CSVs for current results.
- Guizar-Sicairos, Thurman and Fienup, *Efficient subpixel image registration algorithms*, Optics Letters 33(2), 156–158 (2008).

Developed from the SEMICON India Hackathon 2026 challenge. Krish Deshpande led the original algorithm work and Shubh Garg led data and evaluation. Cite **Krish Deshpande and Shubh Garg, Drift-Sense v1.0.0 (2026)** with the frozen tag above. The repository has no standalone software licence.
