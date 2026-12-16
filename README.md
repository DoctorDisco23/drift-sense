# Drift-Sense

[![Drift-Sense CI](https://github.com/DoctorDisco23/drift-sense/actions/workflows/ci.yml/badge.svg)](https://github.com/DoctorDisco23/drift-sense/actions/workflows/ci.yml)

A deterministic, zero-shot computer-vision engine for sub-pixel wafer-inspection alignment with certified graceful failure.

Drift-Sense re-locates microscopic wafer sites inside highly periodic semiconductor layouts (DRAM arrays, FinFET gates) at sub-pixel precision, with no training data, no GPU, and no learned weights. Every decision is mathematically inspectable, and every uncertain measurement is rejected rather than guessed.

Status: v1.0.0 - feature-frozen, CI-guarded.

## Problem Statement

Wafer-inspection tools must return to the exact same microscopic site thousands of times per day. Thermal expansion, vibration, and mechanical slack cause navigation drift, while periodic layouts make the wrong location look nearly identical to the right one. Classical template matching and Fourier-domain registration break down exactly where precision matters most.

Task definition: given a 1000x1000 reference image (100x view) and a 1000x1000 search image (10x view) containing the reference pattern at approximately 10x reduced scale (robustness window 9:1 to 11:1, plus or minus 2 degrees of rotation), return the target centre in search-image pixels.

## Method

```mermaid
flowchart TD
    S["Search image S (1000x1000, 10x view)"] --> PRE
    R["Reference image R (1000x1000, 100x view)"] --> PRE
    PRE["1. Adaptive preprocessing: CLAHE + Gaussian denoise"] --> NCC
    NCC["2. Multi-scale NCC search: 9:1 to 11:1 scale window, +/-2 deg rotation refine"] --> NMS
    NMS["3. NMS peak extraction: 2D dilation, top-K peaks"] --> PER
    PER["4. Periodicity awareness: grid-ambiguity detection, high-res re-verify, stage-drift prior"] --> CONF
    CONF["5. Graceful-failure confidence: peak ambiguity ratio + peak-to-side-lobe ratio"] --> GATE{"Accept? C >= 0.20"}
    GATE -- accept --> SUB["6. Quadratic sub-pixel refinement"]
    GATE -- low confidence --> FB["ORB + RANSAC geometric fallback"]
    SUB --> OUT["Output: (x, y), confidence, status"]
    FB --> OUT
```

Design principles:

- Deterministic signal processing only. No learned components, therefore no unbounded failure modes.
- Normalized cross-correlation is invariant to linear intensity shifts, preserving accuracy under illumination change.
- Periodic ambiguity is treated as a detection problem, not a matching problem: competing grid aliases are identified and the measurement is withheld.
- A physics-informed stage-drift prior (drift is small, so the true site lies near the ROI centre) resolves residual ties.

## Results

### Clean seeded benchmark (40 cases, seed 42, bit-for-bit reproducible)

| Metric | Value |
|---|---|
| Median localization error | 0.068 px |
| Unique-texture cases: mean / max error | 0.060 px / 0.212 px |
| Highly periodic cases | Flagged and withheld by the confidence metric |
| Mean runtime (CPU-only) | 1.72 s (P95 6.09 s when rotation refinement activates) |

### Robustness sweep: 600 evaluations (40 cases x 15 physical degradations)

Degradation models: Poisson shot noise (SEM electron-counting statistics), defocus blur, anisotropic motion blur, JPEG compression, non-linear gamma illumination, plus or minus 2 degrees rotation, and a combined-severe profile.

| Prediction class | Count | Mean error | Within 0.5 px | Within 1.0 px |
|---|---|---|---|---|
| Accepted (confidence >= 0.20) | 450 | 0.278 px | 85.1 % | 94.0 % |
| Rejected (quarantined) | 150 | 17.16 px | - | - |

The rejected class is the feature: periodic grid aliases and severely corrupted frames are detected and withheld from the metrology loop instead of being silently reported.

### Baseline comparison: Guizar-Sicairos (2008) DFT phase correlation

The baseline is fairly normalized: identical bounded scale and rotation search, identical preprocessing.

| Degradation | Drift-Sense mean error (px) | DFT baseline mean error (px) |
|---|---|---|
| Clean | 1.479 * | 0.145 |
| Shot noise, heavy | 0.101 | 25.176 |
| Defocus, heavy | 0.130 | 120.198 |
| Motion blur, heavy | 30.069 * | 171.872 |
| Combined severe | 21.768 * | 335.341 |

\* Raw means include hard periodic cases that Drift-Sense flags and withholds. On accepted predictions, Drift-Sense holds 0.278 px mean error across all degradations. On clean periodic layouts the DFT baseline can lock correctly, but that lock collapses under any sensor degradation, where phase correlation aliases catastrophically. Drift-Sense operates under a different contract: emit sub-pixel coordinates only when they are verifiable.

### Ablation study

| Configuration | Mean error (px) |
|---|---|
| Full pipeline | 1.479 |
| Without multi-scale search | 96.286 |
| Without preprocessing | 56.047 |
| Without sub-pixel refinement | 1.380 |

## Graceful-Failure Confidence Metric

Raw NCC peak score is unreliable under periodicity: catastrophic periodic failures still score 0.77 to 0.87. Drift-Sense therefore scores every candidate with three deterministic factors:

- Peak ambiguity ratio: primary peak divided by the strongest competing peak outside a local exclusion window. Collapses toward 1.0 when a periodic alias is nearly as strong as the true match.
- Peak-to-side-lobe ratio (PSR): sharpness of the correlation peak against its background.
- Raw peak strength: bounded NCC quality factor.

Combined confidence = raw_factor x ambiguity_factor x psr_factor, where ambiguity_factor = 1 - 1/ratio and psr_factor = PSR / (PSR + 5). The acceptance threshold C >= 0.20 was calibrated on the 600-evaluation sweep and is frozen for v1.0.

## Installation and Quickstart

```bash
git clone https://github.com/DoctorDisco23/drift-sense.git
cd drift-sense
pip install -e .

python generate_synthetic.py           # seeded 40-case benchmark + ground truth
python run_baseline.py                 # full evaluation -> results/metrics.csv
python run_ablation.py                 # module-level ablation study
python run_confidence_calibration.py   # confidence vs error calibration table
python run_degradation_sweep.py        # 600-evaluation robustness sweep (--quick for 3 cases)
```

## Repository Layout

```
drift-sense/
├── generate_synthetic.py         # seeded benchmark generator
├── run_baseline.py               # evaluation harness
├── run_ablation.py               # ablation study
├── run_confidence_calibration.py # confidence threshold calibration
├── run_degradation_sweep.py      # degradation sweep + DFT baseline
├── test_day1.py                  # integration smoke test (used by CI)
├── pyproject.toml                # pip-installable packaging
├── src/
│   ├── matcher.py                # deterministic NCC engine + confidence + fallback
│   ├── confidence.py             # graceful-failure metric (peak ratio + PSR)
│   ├── degradations.py           # physics-grounded degradation suite
│   ├── baselines.py              # normalized Guizar-Sicairos DFT baseline
│   ├── preprocess.py             # CLAHE / denoise / normalization
│   ├── peaks.py                  # legacy NMS / periodicity utilities
│   ├── evaluate.py               # metrics reporter
│   └── visualize.py              # ground-truth vs prediction overlays
├── data/synthetic/               # 1000x1000 pairs + ground_truth.csv
├── results/                      # metrics, predictions, sweep tables
└── .github/workflows/ci.yml      # CI with accuracy regression guard
```

## Reproducibility and Continuous Integration

- All benchmarks are seeded (seed 42) and bit-for-bit reproducible.
- CI installs the package from pyproject.toml, regenerates the benchmark, runs the full evaluation, and fails the build if mean error exceeds 3.0 px or the sub-pixel rate drops below 70 %. The v1.0 accuracy bounds are machine-enforced, not memory-enforced.

## Limitations

- Highly periodic layouts under degradation are rejected, not resolved, in v1.0. The contract is certified graceful failure, not silent guessing.
- Severe anisotropic motion blur broadens and skews the NCC peak, producing bounded (sub-3-px) degradation on accepted unique-texture cases.
- CPU-only by design. P95 latency rises when the bounded rotation search activates.

## Origin and Team

Developed from the SEMICON India Hackathon 2026 problem statement (Applied Materials).

- Krish - algorithm lead
- Shubh Garg - data and evaluation lead

The v1.0 capstone upgrade (December 2026) added robustness characterization, the graceful-failure confidence metric, the DFT baseline comparison, pip packaging, and CI regression guards.

## References

- Guizar-Sicairos, M., Thurman, S. T., and Fienup, J. R. (2008). Efficient subpixel image registration algorithms. Optics Letters, 33(2), 156-158.
- Bushnell, M. L. Semiconductor Physical Design. Periodic lattice model.
- Goldstein, J. I. et al. Scanning Electron Microscopy and X-Ray Microanalysis. Shot noise and detector degradation models.
- Slocum, A. H. Precision Machine Design. Bounded stage-drift prior.

## Citation

```bibtex
@software{drift_sense_v1,
  title  = {Drift-Sense: Deterministic Zero-Shot Sub-Pixel Wafer Alignment with Graceful Failure},
  author = {Garg, Shubh and Krish},
  year   = {2026},
  version= {1.0.0},
  url    = {https://github.com/DoctorDisco23/drift-sense}
}
```