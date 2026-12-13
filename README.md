# Fine-mesh stress corrections in three-dimensional rock models

This repository accompanies *Learning Fine-Mesh Stress Corrections from Coarse Elastic Responses and Reciprocity in Three-Dimensional Rock Models*. It contains the code and processed inputs needed to reconstruct the main stress-recovery experiment and its hollow-cylinder validation.

The calculation prescribes a normalized volumetric eigenstrain in a homogeneous elastic solid. The reference is the compression-positive mean stress on the refined mesh, averaged over each parent cell. These are numerical reference fields. The source experiments supplied deformation patterns, without physical stress labels for this calculation.

## Reproduce the primary comparison

Use Python 3.12 in a fresh environment. In the repository directory, run

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

The default CPU run verifies the input checksum, reconstructs the coarse response from unit loads, and fits the discrepancy from 32 calibration fields. The script evaluates the local, distance-only, far-field and full models on the same 125 fields. It also checks the projection identity on a frozen convolutional prediction, counts cell-level error increases, computes specimen bootstrap intervals and tests rounded reciprocal constraints. Values of E2, energy error and high-magnitude overlap print as percentages. Each specimen receives equal weight after averaging observations within that specimen.

The local model at radius 3.5 should give about 0.56514% relative field error and the proposed method about 0.07413%. The full and bounded projections use the same stored CNN prediction and orthonormal calibration basis. Rounding results can vary with the singular vector basis returned by numerical libraries.

## Additional checks

```sh
python -B reproduce.py --verify-fem --folds --annular
```

Each switch also works on its own.

- `--verify-fem` resolves all 157 coarse and refined fields. It constructs the complete fine operator from symmetry-distinct unit loads and checks the relative Frobenius error. The refined solve uses banded Cholesky and shares the element formulation with the reference calculation.
- `--folds` repeats the four grouped folds. No specimen contributes fields to both sides of a fold.
- `--annular` removes a radius-two central region, sets the Poisson ratio to 0.30, recomputes the 157 solution pairs and fits a separate correction on that geometry. The expected mean error is approximately 0.10338%. This test reuses the original strain patterns.

The scripts run serially and write their diagnostics to standard output. The extended checks require additional memory for the fine stiffness matrix and band factorization. The code needs no network access after environment setup.

## Inputs and implementation

- `fields.npz` contains the active-cell mask with shape (14, 12, 12) in z, y, x order and the paired fields. The prefixes `cal_` and `test_` distinguish the 12 calibration specimens from the six evaluation specimens. The suffixes `x`, `co` and `fine` denote the imposed input and the two finite element responses. Each array has 1568 active cells in NumPy Boolean-index order and one column per observation. The arrays `id` and `step` under each prefix identify the specimen and zero-based observation. The array `frozen_cnn` stores the uncorrected ensemble field in evaluation order.
- `elasticity.py` implements fully integrated trilinear bricks, the rigid-motion gauge, volume averaging and symmetry operations.
- `reproduce.py` implements the response weighting, row regression, symmetric completion and numerical checks. The test reference fields enter scoring and verification only.
- `neural.py` supplies optional training and evaluation of the convolutional and Fourier baselines.

The compact data cover the base-domain experiments and recalibration on the hollow cylinder. The larger sampling-budget studies, additional specimens and raw tomograms require the separate source data. See [data sources and processing](DATA_SOURCES.md) for original identifiers, attribution, processing and reuse terms.

## Optional neural retraining

Install PyTorch separately for the intended processor. The reference runs used PyTorch 2.11 with CUDA 12.8 for the CNN and CPU execution for the Fourier model. The default replay requires only NumPy and SciPy.

```sh
python -B neural.py cnn
python -B neural.py fourier
```

The CNN uses CUDA when available. Pass `--cpu` to run it on a CPU. The script runs three seeds sequentially, trains for 48 epochs, reverses the spatial transformations and averages the estimates. Numerical differences between devices and library versions can change the trained predictions. The frozen CNN in the input archive provides a fixed starting point for the reciprocal projection test.
