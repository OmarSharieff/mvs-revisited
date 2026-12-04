"""Inspect cached TempleSparseRing depths and compare fusion experiments.

Place this file in code/ and run it from the project root.
The shared results/real directory is read-only for this script.
No foreground masks or manual annotations are required.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage.draw import polygon

from mvs import fuse, project, save_ply

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results' / 'real'
OUT = ROOT / 'results' / 'temple_improvement'
VIEWS = (0, 4, 8, 12)
CROP = (45, 115, 65, 25)


def load_inputs():
    """Load exactly the images, cameras, depths and confidence used in baseline."""
    with np.load(BASE / 'inputs.npz') as data:
        images = data['images']
        box = data['box']
        cameras = [dict(K=k, R=r, t=t) for k, r, t in
                   zip(data['K'], data['R'], data['t'])]
    with np.load(BASE / 'maps.npz') as data:
        depths = data['depth']
        confidence = data['confidence']
    if (images.shape != (16, 120, 160, 3) or
            depths.shape != (16, 120, 160) or
            confidence.shape != depths.shape or len(cameras) != 16):
        raise ValueError('Expected the saved 16-view, 160x120 temple baseline.')
    return images, cameras, box, depths, confidence


def load_mesh(path):
    """Read the ASCII triangular PLY format written by mvs.save_ply."""
    with path.open(encoding='utf-8') as file:
        vertex_count = face_count = None
        for line in file:
            if line.startswith('element vertex '):
                vertex_count = int(line.split()[2])
            elif line.startswith('element face '):
                face_count = int(line.split()[2])
            elif line.strip() == 'end_header':
                break
        if vertex_count is None or face_count is None:
            raise ValueError(f'Invalid PLY: {path}')
        vertices = np.array([list(map(float, file.readline().split()[:3]))
                             for _ in range(vertex_count)]).reshape(-1, 3)
        faces = []
        for _ in range(face_count):
            row = list(map(int, file.readline().split()))
            if len(row) != 4 or row[0] != 3:
                raise ValueError('Expected triangular faces.')
            faces.append(row[1:])
    return vertices, np.asarray(faces, dtype=int).reshape(-1, 3)


def compact_mesh(vertices, faces):
    """Keep referenced vertices and remap triangle indices; leave geometry alone."""
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    used, remapped = np.unique(faces.ravel(), return_inverse=True)
    return vertices[used], remapped.reshape(-1, 3)


def triangle_mask(vertices, faces, camera, shape):
    """Rasterize triangle silhouettes at image pixel centers (no point splats)."""
    mask = np.zeros(shape, dtype=bool)
    if not len(faces):
        return mask
    uv, z = project(vertices, **camera)
    valid = (z > 0) & np.isfinite(uv).all(axis=1)
    # The temple is in front of every camera; triangles crossing the camera
    # plane are skipped rather than clipped.
    triangles = uv[faces[valid[faces].all(axis=1)]]
    h, w = shape
    if len(triangles):
        low = triangles.min(axis=1)
        high = triangles.max(axis=1)
        inside = ((high[:, 0] >= 0) & (low[:, 0] <= w - 1) &
                  (high[:, 1] >= 0) & (low[:, 1] <= h - 1))
        for tri in triangles[inside]:
            rr, cc = polygon(tri[:, 1], tri[:, 0], shape=shape)
            mask[rr, cc] = True
    return mask


def scatter_vertices(axis, image, vertices, camera):
    axis.imshow(image)
    if len(vertices):
        uv, z = project(vertices, **camera)
        ok = (z > 0) & np.isfinite(uv).all(axis=1)
        axis.scatter(uv[ok, 0], uv[ok, 1], s=.3, c='cyan', alpha=.4)


def overlay(axis, image, mask):
    """Transparent cyan overlay on a photo."""
    axis.imshow(image)
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = (0, 1, 1, .40)
    axis.imshow(rgba)


def finish_figure(fig, axes, image, path, crop=None):
    h, w = image.shape[:2]
    limits = crop or (-.5, w - .5, h - .5, -.5)
    for ax in axes:
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def depth_limits(depths):
    finite = depths[np.isfinite(depths)]
    if not len(finite):
        return .50, .65
    low, high = float(finite.min()), float(finite.max())
    return (low, high) if high > low else (low - .001, high + .001)


def inspect(images, cameras, depths):
    """Compare all stored vertices, used vertices and actual triangle coverage."""
    dest = OUT / 'inspection'
    dest.mkdir(parents=True, exist_ok=True)
    vertices, faces = load_mesh(BASE / 'mesh.ply')
    used, compact_faces = compact_mesh(vertices, faces)
    counts = dict(total_vertices=len(vertices), referenced_vertices=len(used),
                  unused_vertices=len(vertices) - len(used), faces=len(faces))
    (dest / 'vertex_counts.json').write_text(json.dumps(counts, indent=2))
    print(counts)
    vmin, vmax = depth_limits(depths)
    for i in VIEWS:
        image = images[i]
        mask = triangle_mask(used, compact_faces, cameras[i], depths[i].shape)
        crops = [('full', None)]
        if i == 0:
            crops.append(('detail', CROP))
        for label, crop in crops:
            fig, axes = plt.subplots(1, 5, figsize=(18, 4))
            axes[0].imshow(image)
            depth_plot = axes[1].imshow(depths[i], vmin=vmin, vmax=vmax)
            fig.colorbar(depth_plot, ax=axes[1], label='Camera-z (m)', shrink=.65)
            scatter_vertices(axes[2], image, vertices, cameras[i])
            scatter_vertices(axes[3], image, used, cameras[i])
            overlay(axes[4], image, mask)
            for ax, title in zip(axes, ('Photo', 'Depth', 'All vertices',
                                       'Referenced vertices', 'Triangle silhouette')):
                ax.set_title(title)
            finish_figure(fig, axes, image, dest / f'view_{i:02d}_{label}.png', crop)


def run_experiment(name, images, cameras, box, depths, confidence,
                   min_conf, voxel_mm, baseline_silhouettes):
    """Filter cached depths and fuse them without changing the shared baseline."""
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)

    # Only finite depths with positive confidence can contribute to fusion.
    original_valid = (np.isfinite(depths) & np.isfinite(confidence)
                      & (confidence > 0))
    valid = original_valid & (confidence >= min_conf)
    filtered_depth = np.where(valid, depths, np.nan)
    filtered_conf = np.where(valid, confidence, 0.0)

    # Time fusion alone, not plotting or disk writes.
    start = perf_counter()
    vertices, faces = fuse(filtered_depth, filtered_conf, cameras, box,
                           voxel=voxel_mm / 1000.)
    fusion_seconds = perf_counter() - start
    raw_vertices = len(vertices)
    vertices, faces = compact_mesh(vertices, faces)
    save_ply(dest / 'mesh.ply', vertices, faces)

    # Count valid depths for each view. Projected mesh area is measured only
    # for the four displayed views, and is NOT an accuracy metric.
    per_view = []
    vmin, vmax = depth_limits(depths)
    for i, image in enumerate(images):
        row = dict(view=i, valid_depth_pixels=int(valid[i].sum()),
                   valid_depth_fraction=float(valid[i].mean()),
                   projected_mesh_pixels=None)
        if i in VIEWS:
            predicted = triangle_mask(vertices, faces, cameras[i], depths[i].shape)
            row['projected_mesh_pixels'] = int(predicted.sum())
            fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
            axes[0].imshow(image)
            depth_plot = axes[1].imshow(filtered_depth[i], vmin=vmin, vmax=vmax)
            fig.colorbar(depth_plot, ax=axes[1], label='Camera-z (m)', shrink=.65)
            overlay(axes[2], image, baseline_silhouettes[i])
            overlay(axes[3], image, predicted)
            for ax, title in zip(axes, ('Photo', 'Filtered depth',
                                       'Original mesh', 'Experiment mesh')):
                ax.set_title(title)
            fig.suptitle(f'{name} | Camera {i} | confidence >= {min_conf:.2f} | {voxel_mm:g} mm voxels')
            finish_figure(fig, axes, image, dest / f'view_{i:02d}.png')
            if i == 0:
                # Extra close-up of the pillar opening used in the initial check.
                fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
                axes[0].imshow(image)
                overlay(axes[1], image, baseline_silhouettes[i])
                overlay(axes[2], image, predicted)
                for ax, title in zip(axes, ('Photo', 'Original mesh', 'Experiment mesh')):
                    ax.set_title(title)
                finish_figure(fig, axes, image, dest / 'view_00_detail.png', CROP)
        per_view.append(row)

    with (dest / 'per_view.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(per_view[0]))
        writer.writeheader()
        writer.writerows(per_view)

    # These are descriptive statistics, not ground-truth accuracy scores.
    valid_count = int(valid.sum())
    original_count = int(original_valid.sum())
    result = dict(
        experiment=name, min_confidence=min_conf, voxel_mm=voxel_mm,
        band_mm=4 * voxel_mm, valid_depth_pixels=valid_count,
        valid_depth_fraction=float(valid.mean()),
        retained_depth_fraction=valid_count / original_count if original_count else None,
        raw_vertices=raw_vertices, referenced_vertices=len(vertices),
        unused_vertices=raw_vertices - len(vertices), faces=len(faces),
        fusion_seconds=fusion_seconds,
    )
    (dest / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(f'{name}: {valid_count} valid depths | {len(vertices)} vertices | '
          f'{len(faces)} faces | {fusion_seconds:.3f} s', flush=True)
    return result


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['inspect', 'experiments'])
    args = parser.parse_args()
    images, cameras, box, depths, confidence = load_inputs()
    if args.stage == 'inspect':
        inspect(images, cameras, depths)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    vertices, faces = load_mesh(BASE / 'mesh.ply')
    vertices, faces = compact_mesh(vertices, faces)
    baseline_silhouettes = {
        i: triangle_mask(vertices, faces, cameras[i], depths[i].shape)
        for i in VIEWS
    }
    # Change one experimental setting at a time relative to the baseline.
    experiments = [
        ('E0_baseline', 0.00, 4.),
        ('E1_conf005', 0.05, 4.),
        ('E2_conf010', 0.10, 4.),
        ('E3_conf020', 0.20, 4.),
        ('E4_voxel2mm', 0.00, 2.),
    ]
    rows = [run_experiment(name, images, cameras, box, depths, confidence,
                           min_conf, voxel, baseline_silhouettes)
            for name, min_conf, voxel in experiments]
    with (OUT / 'comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'protocol.json').write_text(json.dumps({
        'input': 'results/real/inputs.npz, maps.npz and mesh.ply',
        'input_sha256': {name: sha256(BASE / name) for name in
                         ('inputs.npz', 'maps.npz', 'mesh.ply')},
        'foreground_masks': 'not used',
        'metrics': 'descriptive counts and runtime; no ground-truth accuracy',
        'timing': 'fusion only, excludes depth estimation, rasterization, plotting',
        'band': 'four voxels; changes with voxel size in original fuse()',
        'visualization': 'triangle silhouettes of retained faces; same depth scale',
        'views_inspected': list(VIEWS),
        'experiments': [dict(name=n, min_confidence=c, voxel_mm=v)
                        for n, c, v in experiments],
    }, indent=2))
    print('Saved results/temple_improvement/comparison.csv', flush=True)


if __name__ == '__main__':
    main()
