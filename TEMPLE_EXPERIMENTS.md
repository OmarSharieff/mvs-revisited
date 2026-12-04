# Temple Reconstruction Validation and Improvement

## 1. Objective

Evaluate the TempleSparseRing reconstruction produced by the Multi-View Stereo Revisited implementation, identify reconstruction artifacts, and investigate the effects of confidence filtering and volumetric grid resolution.

## 2. Baseline Configuration

- Dataset: TempleSparseRing
- Number of camera views: 16
- Processed image resolution: 160 × 120
- NCC window size: 5 × 5
- NCC threshold: 0.6
- Coarse depth step: 2.5 mm
- Voxel resolution: 4 mm

## 3. Initial Reconstruction Inspection

All eight existing unit tests passed successfully in 0.48 seconds.

The original mesh contained 14,680 vertices and 17,848 triangular faces. Of these vertices, 4,118 (28.05%) were not referenced by any retained triangular face.

A corrected inspection procedure excluded unused vertices and projected the retained triangular surfaces into the original camera images.

Inspection of cameras 0, 4, 8 and 12 demonstrated that removing unused vertices reduced visual clutter but did not eliminate the reconstruction artifacts. Unwanted geometry persisted between pillars and outside the temple silhouette, while some genuine foreground regions remained unreconstructed.

## 4. Experimental Methodology

Five experiments were conducted using identical cached depth maps, confidence maps, camera parameters and bounding boxes.

The minimum confidence threshold was varied between 0.00, 0.05, 0.10 and 0.20. A separate experiment reduced the voxel resolution from 4 mm to 2 mm.

Automatic foreground masking was initially explored but excluded from the final experiments because the intensity-based segmentation incorrectly classified portions of the background cloth as foreground.

## 5. Quantitative Results

| Experiment | Confidence | Voxel (mm) | Valid depths | Referenced vertices | Faces | Fusion time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0.00 | 4 | 81066 | 10562 | 17848 | 34.48 |
| E1 | 0.05 | 4 | 80269 | 10465 | 17672 | 36.81 |
| E2 | 0.10 | 4 | 77673 | 10226 | 17234 | 37.03 |
| E3 | 0.20 | 4 | 68370 | 9200 | 15204 | 33.51 |
| E4 | 0.00 | 2 | 81066 | 49174 | 77438 | 348.50 |

## 6. Discussion

Increasing the minimum confidence threshold reduced the number of retained depth estimates and reconstructed triangles. At a threshold of 0.20, approximately 15.66% of the original depth estimates were rejected. However, the major reconstruction artifacts remained visible, and additional missing surface regions appeared.

Reducing the voxel size from 4 mm to 2 mm increased the number of triangular faces by approximately 4.34 times and the measured fusion runtime by approximately 10.1 times. Despite the denser reconstruction, unwanted geometry between the pillars remained visible.

The voxel resolution experiment also changed the fusion distance band from 16 mm to 8 mm due to the existing implementation.

The observations are consistent with the silhouette-related artifacts discussed in Section 4.6 of the original research paper. Incorrect depth matches, sparse viewpoints, reduced image resolution and the approximate volumetric fusion method are potential contributing factors.

## 7. Limitations

The original temple ground-truth mesh was unavailable. Consequently, official geometric accuracy and completeness metrics could not be calculated.

Mesh vertex and face counts describe reconstruction complexity rather than geometric accuracy. Visual comparisons were therefore used to assess reconstruction artifacts.

The recorded fusion runtimes represent individual measurements and exclude depth estimation and visualization.

## 8. Conclusion

Confidence filtering and finer voxel resolution did not sufficiently resolve the observed reconstruction artifacts. Although these modifications changed reconstruction complexity, neither demonstrated a clear overall improvement in visual quality.

The original baseline configuration was retained because it offers lower computational cost without a demonstrated disadvantage relative to the tested alternatives.

## 9. Reproducibility

Execute the following commands from the repository root with the baseline reconstruction available:

```bash
python -m pytest tests -q
python code/temple_improvement.py inspect
python code/temple_improvement.py experiments
```

Experimental outputs are stored in `results/temple_improvement/`, including quantitative comparisons and visual inspection figures.