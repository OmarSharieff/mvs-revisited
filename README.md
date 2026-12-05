# Multi-View Stereo Revisited

Computer Vision research paper reproduction project — Vrije Universiteit Brussel (VUB), academic year 2026–2027.

This project is an AI-assisted partial reproduction of the multi-view stereo (MVS) algorithm described by Goesele, Curless and Seitz. It estimates depth from calibrated RGB images using normalized cross-correlation (NCC) and merges the resulting depth maps into a triangular 3D mesh using confidence-weighted volumetric fusion.

## Reference paper

Michael Goesele, Brian Curless, and Steven M. Seitz. **Multi-View Stereo Revisited.** Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR), 2006, vol. 2, pp. 2402–2409. DOI: [10.1109/CVPR.2006.199](https://doi.org/10.1109/CVPR.2006.199).

The original paper is included as `paper.pdf`.

## Project objectives

- Implement the paper's conservative multi-view depth estimation procedure and an approximate volumetric fusion method.
- Validate estimated depths against analytical ground truth on a synthetic cube.
- Compare cube surfaces reconstructed from true and estimated depths, different weights, and different fusion settings.
- Reconstruct TempleSparseRing and investigate artifacts using multiple camera views, confidence thresholds and voxel resolutions.

## Repository structure

```text
mvs-revisited/
├── code/
│   ├── mvs.py                       # Projection, NCC, depth search and fusion
│   ├── synthetic.py                 # Synthetic cube and ground-truth depths
│   ├── main.py                      # Synthetic and real reconstruction runner
│   ├── download.py                  # Temple dataset acquisition
│   ├── check_cube_depth.py           # Cube depth validation
│   ├── compare_cube_surfaces.py      # Cube fusion experiments and metrics
│   ├── inspect_temple.py             # Original single-view inspection
│   ├── temple_improvement.py         # Corrected inspection and experiments
│   └── report.py                    # Original draft report generator
├── data/
│   ├── README-data.txt
│   └── templeSparseRing/            # Downloaded if needed
├── results/
│   ├── baseline/                    # Synthetic baseline
│   ├── window3/, window9/            # NCC window experiments
│   ├── threshold04/, threshold08/   # NCC threshold experiments
│   ├── textureless/                 # Weak-texture experiment
│   ├── real/                        # Temple baseline
│   ├── cube_fusion/                 # Five cube surface experiments
│   └── temple_improvement/          # Multi-view inspection and five experiments
├── tests/
│   ├── test_core.py
│   └── test_cube_fusion_metrics.py
├── TEMPLE_EXPERIMENTS.md
├── VALIDATION.md
├── contributions.csv
├── algorithm.txt
├── data_link.txt
├── paper.pdf
├── report.pdf
├── requirements.txt
├── run.sh
└── README.md
```

## Installation

Use Python 3.11 (the recorded experiment environment used Python 3.11.9). All dependencies are listed in `requirements.txt`: NumPy, SciPy, scikit-image, Matplotlib, Pillow, ReportLab and pytest. The pipeline uses the CPU and does not require a GPU.

Clone the repository:

```bash
git clone https://github.com/OmarSharieff/mvs-revisited.git
cd mvs-revisited
```

Linux / macOS / WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (Git Bash, with native Windows Python):

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

Windows users can also use WSL with the Linux instructions. Do not reuse a Windows virtual environment inside WSL or vice versa. A new clone requires installation of the pinned dependencies; a clean-environment installation still needs final verification.

## Reproduce all experiments

After activating the environment, execute the following single command from the project root:

```bash
bash run.sh
```

The wrapper executes the tests, six synthetic reconstruction configurations, cube depth validation, five cube fusion cases, the real temple reconstruction, multi-view temple inspection and five temple fusion experiments. It stops on the first error. Internet access is needed for the initial dataset download if the local data is absent. No source path edits or manual foreground masks are required.

The run regenerates experiment outputs, including cached depths, meshes, figures and metrics. It does not regenerate `report.pdf`: the original `code/report.py` needs to be updated for the newly added metric formats and experiments before it can build the final report.

## Run individual tasks

### 1. Unit tests

```bash
python -m pytest tests -q
```

Expected: `12 passed` (8 core tests and 4 cube-fusion metric tests; runtime depends on the system).

### 2. Synthetic reconstruction and cube depth validation

```bash
python code/main.py --suite --size 48
python code/check_cube_depth.py
```

The synthetic runner creates 12 calibrated 48 × 48 views of a 150 mm cube and analytical ground-truth depth maps. The baseline uses a 5 × 5 NCC window, threshold 0.6, a 5 mm coarse depth step and 4 mm fusion voxels. The suite varies NCC window size, NCC threshold and texture. The depth check compares valid predictions against ground truth and saves `cube_depth_view_0.png` and `cube_depth_view_3.png` in the project root.

### 3. Cube surface fusion

Run the synthetic baseline first, then:

```bash
python code/compare_cube_surfaces.py
```

Five cases compare true and estimated depths, uniform and confidence weights, a finer voxel grid, and the removal of background-centered depth estimates. Outputs are saved in `results/cube_fusion/`, including `metrics.csv`, `metrics.json`, `mesh_A.ply` through `mesh_E.ply`, `cube_surfaces.png` and `cube_surfaces_extra.png`.

### 4. Temple reconstruction

```bash
python code/download.py
python code/main.py --data data/templeSparseRing --box -0.073568 0.021728 -0.012445 0.028855 0.181892 0.062736
```

The real dataset contains 16 calibrated 640 × 480 images. Images are resized to 160 × 120 using bilinear interpolation; the camera intrinsics are adjusted to the new resolution. Reconstruction uses the supplied bounding box, a 5 × 5 NCC window, threshold 0.6 and a 2.5 mm coarse depth step. Outputs are stored in `results/real/`.

### 5. Temple inspection and fusion experiments

Run the real baseline first, then:

```bash
python code/temple_improvement.py inspect
python code/temple_improvement.py experiments
```

The inspection compares all vertices, referenced vertices and projected triangular silhouettes for cameras 0, 4, 8 and 12, including a close-up of camera 0. The experiments reuse the cached depth and confidence maps, varying the minimum confidence and voxel size without overwriting `results/real/`.

Outputs are stored in `results/temple_improvement/`, including `inspection/`, five experiment folders, `comparison.csv` and `protocol.json`. The original `inspect_temple.py` is retained for historical comparison; the new inspection supersedes it in the reproduction workflow. See `TEMPLE_EXPERIMENTS.md` for the detailed discussion.

## Data acquisition

- **Synthetic cube:** generated locally by `code/synthetic.py`; no external dataset is required. Ground-truth depths and the exact cube geometry are used for evaluation and designated controlled fusion cases.
- **TempleSparseRing:** original Middlebury MVS benchmark dataset. [Dataset website](https://vision.middlebury.edu/mview/data/) | [Download ZIP](https://vision.middlebury.edu/mview/data/data/templeSparseRing.zip). `code/download.py` downloads and extracts the archive if the camera file is absent. See `data/README-data.txt` and `data_link.txt` for data instructions. The original temple ground-truth mesh is not available in the project.

## Expected results

These are recorded reference results, not guaranteed exact runtimes. Small floating-point differences may occur across environments.

### Synthetic depth experiments

| Run | Depth MAE (mm) ↓ | P90 depth error (mm) ↓ | Foreground depth coverage ↑ | Stereo time (s) |
|---|---:|---:|---:|---:|
| baseline | 5.352 | 13.214 | 75.24% | 13.25 |
| window3 | 4.847 | 9.788 | 89.14% | 6.49 |
| window9 | 9.183 | 26.826 | 58.40% | 41.99 |
| threshold04 | 8.092 | 20.288 | 91.04% | 14.30 |
| threshold08 | 2.069 | 4.407 | 48.00% | 16.14 |
| textureless | 18.842 | 44.672 | 26.02% | 15.25 |

The baseline predicts 9,750 valid depths, including 2,647 background predictions. Depth MAE and P90 are calculated only on jointly valid foreground pixels. Foreground coverage is a depth-map metric, not 3D surface completeness. Higher NCC thresholds reduce the measured error but also reduce coverage in these experiments.

### Cube surface fusion experiments

| Case | Configuration | P90 surface error (mm) ↓ | Completeness ↑ | Faces |
|---|---|---:|---:|---:|
| A | True depths, uniform weights, 4 mm | 1.785 | 99.99% | 18,812 |
| B | Estimated depths, uniform weights, 4 mm | 12.336 | 95.55% | 41,060 |
| C | Estimated depths, confidence weights, 4 mm | 12.411 | 94.46% | 38,828 |
| D | True depths, uniform weights, 2 mm | 1.396 | 100.00% | 98,408 |
| E | Estimated depths, uniform weights, background removed, 4 mm | 6.247 | 96.21% | 26,470 |

Cube surface error is evaluated using 300,000 area-weighted mesh samples with seed 0. Completeness is the percentage of 50,000 reference points on cube faces visible to at least three cameras that are within 5 mm of a sampled mesh point. This is a synthetic evaluation inspired by the paper, not the official Middlebury benchmark.

Accurate input depths yield substantially lower surface errors. Removing background estimates reduces the P90 surface error by about 49% relative to case B. Confidence weighting alone does not eliminate the spurious geometry in these experiments.

### Temple reconstruction and improvement experiments

| Experiment | Min. confidence | Voxel (mm) | Valid depths | Referenced vertices | Faces | Fusion time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| E0_baseline | 0.00 | 4 | 81,066 | 10,562 | 17,848 | 34.48 |
| E1_conf005 | 0.05 | 4 | 80,269 | 10,465 | 17,672 | 36.81 |
| E2_conf010 | 0.10 | 4 | 77,673 | 10,226 | 17,234 | 37.02 |
| E3_conf020 | 0.20 | 4 | 68,370 | 9,200 | 15,204 | 33.51 |
| E4_voxel2mm | 0.00 | 2 | 81,066 | 49,174 | 77,438 | 348.50 |

The real baseline has a valid-depth fraction of 26.39% across all image pixels, 14,680 raw mesh vertices and 17,848 faces. Of those vertices, 4,118 (28.05%) are unused by retained faces. Its recorded stereo runtime is 113.59 s. Excluding unused vertices reduces visualization clutter but does not change the retained triangular surface. Confidence filtering and a finer grid do not clearly resolve the major silhouette artifacts; the original baseline is retained.

The temple has no accessible ground-truth mesh in this project, so geometric accuracy and 3D completeness are not reported. Vertex and face counts describe mesh complexity, not accuracy. Fusion times above exclude depth estimation and visualization and represent individual measured runs.

## Algorithm and implementation differences

The implementation selects angularly separated neighboring cameras, searches candidate camera-z depths within a bounding box, evaluates RGB NCC using bilinearly sampled patches, and accepts a candidate only if at least two neighboring views pass the correlation threshold. The best accepted candidate is refined with a smaller depth step. Depth maps are fused using confidence-weighted projective signed depth residuals and marching cubes.

- The original paper uses VripPack range-mesh integration; this project uses a projective approximation, without the original grazing-angle and boundary weighting.
- Real images are reduced to 160 × 120 rather than the original 640 × 480.
- Synthetic and real coarse depth steps are 5 mm and 2.5 mm respectively; the refinement spacing is one tenth of the coarse step.
- The fusion band is four times the voxel size, so 4 mm and 2 mm voxel comparisons also change the band from 16 mm to 8 mm.
- Only one controlled synthetic geometry and one real sparse-view dataset are evaluated. The original paper's benchmark accuracy and completeness are not reproduced directly.

See `algorithm.txt` for pseudocode and `TEMPLE_EXPERIMENTS.md` for the temple analysis.

## Reproducibility and outputs

- Random seed: 0 (NumPy and cube surface sampling; synthetic renderer is deterministic).
- Hardware: CPU-only; the recorded environment lists an Intel64 Family 6 Model 141 processor, Python 3.11.9 and Windows platform. See `results/environment.json` for machine-specific details. Complete CPU model and RAM details should be recorded in the final report.
- All scripts use project-relative paths or resolve paths from the script location.
- Original reconstruction runs save `maps.npz`, `inputs.npz`, `mesh.ply`, `diagnostics.png`, `metrics.json` and `mesh.png` when a nonempty mesh exists.
- `results/metrics.csv` and `results/summary.json` contain the most recent invocation of `code/main.py`, not every experiment. Per-run metrics and the separate cube/temple comparison CSV files retain the complete experiment results.
- Runtime measurements depend on hardware; synthetic and real baseline times measure stereo only, whereas temple improvement times measure fusion only.
- Regenerating outputs can modify tracked files. Review `git status` before committing and avoid replacing shared results without team agreement.

## Team and submission status

Individual tasks: cube depth validation, cube surface fusion and temple reconstruction validation/improvement. The contribution log is maintained in `contributions.csv`. AI assistance is acknowledged; the log should reflect actual student work.

**Before submission:** complete all three team members' names and contact details, replace any contribution placeholders, confirm instructor agreement on the approximate fusion and evaluation scope, finalize the report and its reproducibility checklist, and test the full workflow in a fresh environment. The assignment deadline is 21 December 2026. Submit the archive and the separate `algorithm.txt` as specified in the course instructions.
