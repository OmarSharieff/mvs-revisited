"""Fuse the textured cube from true and from estimated depths, then score it.

Every case uses the same fuse() from code/mvs.py:
  A  true depths,       weight 1,          voxel 4 mm
  B  estimated depths,  weight 1,          voxel 4 mm
  C  estimated depths,  weight confidence, voxel 4 mm
  D  true depths,       weight 1,          voxel 2 mm (fuse band = 4 x voxel)
  E  same as B, minus depths whose reference pixel is background
     (paper sec. 4.6); background is judged from the image only.

Meshes are scored against the exact cube, in the spirit of paper sec. 4.7.
Run from any folder: python code/compare_cube_surfaces.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Save plots without opening a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from mvs import fuse, project, save_ply  # noqa: E402
from synthetic import scene  # noqa: E402

MAPS = ROOT / "results" / "baseline" / "maps.npz"
OUT = ROOT / "results" / "cube_fusion"

SEED = 0
HALF = 0.075            # half side of the true cube (m)
IMAGE_SIZE = 48         # cube photos are 48 x 48 pixels
SAMPLES = 300_000       # random points drawn on each mesh
GRID_STEP = 0.0015      # spacing of reference points on the true cube (m)
MIN_VIEWS = 3           # a reference point must be seen by this many cameras
COMPLETE_MM = 5.0       # "covered" if a mesh sample is closer than this
EDGE_MM = 8.0           # samples this close to a cube edge count as "edge"
BACKGROUND_LEVEL = 0.06  # pixel is foreground if any channel is above this
COLOR_MAX_MM = 15.0     # top of the shared color scale


# ---------------------------------------------------------------- geometry

def cube_distance(points, half=HALF):
    """Unsigned distance (m) from each point to the surface of the cube."""
    q = np.abs(points) - half
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(axis=1), 0)
    return np.abs(outside + inside)


def edge_distance(points, half=HALF):
    """Distance (m) from each point to the nearest of the 12 cube edges."""
    gap = np.abs(points) - half          # signed gap to each face plane
    best = np.full(len(points), np.inf)
    # An edge lies where two coordinates equal +-half; the third is free.
    for free in range(3):
        a, b = [axis for axis in range(3) if axis != free]
        along = np.maximum(gap[:, free], 0)   # past the end of the edge
        dist = np.sqrt(gap[:, a] ** 2 + gap[:, b] ** 2 + along ** 2)
        best = np.minimum(best, dist)
    return best


def drop_unused_vertices(vertices, faces):
    """Remove vertices that no triangle uses and renumber the faces."""
    used = np.unique(faces)
    new_index = np.full(len(vertices), -1)
    new_index[used] = np.arange(len(used))
    return vertices[used], new_index[faces]


def triangle_areas(vertices, faces):
    """Area (m^2) of every triangle."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def sample_surface(vertices, faces, count, rng):
    """Draw points uniformly over the mesh area (area-weighted)."""
    areas = triangle_areas(vertices, faces)
    chosen = rng.choice(len(faces), size=count, p=areas / areas.sum())
    # Uniform point inside a triangle: the square-root trick.
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    a, b, c = (vertices[faces[chosen, k]] for k in range(3))
    return (1 - r1) * a + r1 * (1 - r2) * b + r1 * r2 * c


def face_components(faces, vertex_count):
    """Label each triangle with the id of its connected piece."""
    # Two vertices are linked if they share a triangle edge.
    start = faces.ravel()
    end = np.roll(faces, 1, axis=1).ravel()
    links = coo_matrix(
        (np.ones(len(start)), (start, end)), shape=(vertex_count,) * 2
    )
    _, vertex_labels = connected_components(links, directed=False)
    return vertex_labels[faces[:, 0]]


def floating_area_pct(areas, labels):
    """Percent of mesh area that lies outside the largest piece."""
    piece_area = np.bincount(labels, weights=areas)
    return 100 * (1 - piece_area.max() / piece_area.sum())


# ---------------------------------------------------- reference on the cube

def face_grid(half=HALF, step=GRID_STEP):
    """Points at cell centres on all 6 cube faces, with outward normals."""
    ticks = np.arange(-half + step / 2, half, step)
    a, b = [g.ravel() for g in np.meshgrid(ticks, ticks, indexing="ij")]
    points, normals = [], []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for sign in (-1.0, 1.0):
            p = np.zeros((len(a), 3))
            p[:, axis] = sign * half
            p[:, others[0]], p[:, others[1]] = a, b
            n = np.zeros_like(p)
            n[:, axis] = sign
            points.append(p)
            normals.append(n)
    return np.vstack(points), np.vstack(normals)


def view_count(points, normals, cams, size=IMAGE_SIZE):
    """How many cameras see each point: facing the camera and inside the image."""
    count = np.zeros(len(points), int)
    for cam in cams:
        centre = -cam["R"].T @ cam["t"]
        facing = ((centre - points) * normals).sum(axis=1) > 0
        uv, z = project(points, **cam)
        # Pixel k covers [k - 0.5, k + 0.5), so the image is [-0.5, size - 0.5).
        inside = (z > 0) & np.all((uv >= -0.5) & (uv < size - 0.5), axis=1)
        count += facing & inside
    return count


def reference_points(cams):
    """True-cube points seen by at least MIN_VIEWS cameras."""
    points, normals = face_grid()
    return points[view_count(points, normals, cams) >= MIN_VIEWS]


# ----------------------------------------------------------------- scoring

def score_mesh(vertices, faces, reference, rng):
    """All quality numbers for one mesh (distances in mm)."""
    samples = sample_surface(vertices, faces, SAMPLES, rng)
    error_mm = 1000 * cube_distance(samples)
    near_edge = 1000 * edge_distance(samples) < EDGE_MM

    # Completeness: share of reference points with a mesh sample nearby.
    gap_mm = 1000 * cKDTree(samples).query(reference)[0]

    areas = triangle_areas(vertices, faces)
    labels = face_components(faces, len(vertices))
    return dict(
        accuracy90_mm=float(np.percentile(error_mm, 90)),
        completeness_pct=float(100 * np.mean(gap_mm < COMPLETE_MM)),
        edge_p90_mm=float(np.percentile(error_mm[near_edge], 90)),
        face_interior_p90_mm=float(np.percentile(error_mm[~near_edge], 90)),
        pieces=int(labels.max() + 1),
        floating_area_pct=float(floating_area_pct(areas, labels)),
        faces=int(len(faces)),
        vertices=int(len(vertices)),
    )


# ----------------------------------------------------------------- inputs

def unit_weights(depths):
    """Weight 1 for every pixel that has a depth, 0 elsewhere."""
    return np.isfinite(depths).astype(float)


def foreground_from_images(images):
    """Foreground = any color channel above BACKGROUND_LEVEL (image only)."""
    return (np.asarray(images) > BACKGROUND_LEVEL).any(axis=-1)


def build_cases(truth, estimate, confidence, foreground):
    """The five inputs to fuse(): name, label, depths, weights, voxel."""
    no_background = np.where(foreground, estimate, np.nan)
    return [
        ("A", "True depths, w=1", truth, unit_weights(truth), 0.004),
        ("B", "Estimated, w=1", estimate, unit_weights(estimate), 0.004),
        ("C", "Estimated, w=confidence", estimate, confidence, 0.004),
        ("D", "True depths, w=1, voxel 2 mm", truth, unit_weights(truth),
         0.002),
        ("E", "Estimated, w=1, no background", no_background,
         unit_weights(no_background), 0.004),
    ]


# ---------------------------------------------------------------- figures

def draw_mesh(ax, vertices, faces, title, colormap, norm):
    """Draw one mesh, triangles colored by distance to the true cube."""
    centres = vertices[faces].mean(axis=1)
    colors = colormap(norm(1000 * cube_distance(centres)))
    # Same edge color as face color hides thin white seams.
    ax.add_collection3d(Poly3DCollection(
        vertices[faces], facecolors=colors, edgecolors=colors, linewidths=0.3
    ))
    ax.set(xlim=(-0.09, 0.09), ylim=(-0.09, 0.09), zlim=(-0.09, 0.09))
    # zoom only enlarges the drawing; the axis limits stay +-0.09 m.
    ax.set_box_aspect((1, 1, 1), zoom=1.15)
    ax.view_init(elev=22, azim=35)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)


def panel_title(name, label, metrics):
    """Title with the case, accuracy, completeness and piece count."""
    return (
        f"{name}: {label}\n"
        f"acc90 {metrics['accuracy90_mm']:.2f} mm | "
        f"comp {metrics['completeness_pct']:.2f}% | "
        f"pieces {metrics['pieces']}"
    )


def save_figure(path, names, cases, meshes, metrics):
    """One column per case, one shared 0-15 mm color bar."""
    colormap = plt.get_cmap("viridis")
    norm = plt.Normalize(0, COLOR_MAX_MM)
    fig = plt.figure(figsize=(4.2 * len(names) + 1, 4.6))
    fig.subplots_adjust(left=0, right=0.88, bottom=0, top=0.86, wspace=0)
    for column, name in enumerate(names):
        ax = fig.add_subplot(1, len(names), column + 1, projection="3d")
        label = cases[name][1]
        draw_mesh(ax, *meshes[name], panel_title(name, label, metrics[name]),
                  colormap, norm)
    bar = plt.cm.ScalarMappable(norm=norm, cmap=colormap)
    bar_axis = fig.add_axes([0.9, 0.15, 0.015, 0.6])  # left, bottom, w, h
    fig.colorbar(bar, cax=bar_axis, extend="max",
                 label="distance to true cube (mm)")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT).as_posix()}")


# ----------------------------------------------------------------- output

def write_metrics(rows, settings):
    """Save metrics as CSV and as JSON (with the settings)."""
    with open(OUT / "metrics.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(settings=settings, cases=rows)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def settings_record():
    """Every setting that affects the numbers."""
    return dict(
        seed=SEED, rng="numpy default_rng(seed), fresh for each case",
        maps=MAPS.relative_to(ROOT).as_posix(),
        scene="scene(48, True)", cube_half_m=HALF, samples=SAMPLES,
        reference_step_m=GRID_STEP, min_views=MIN_VIEWS,
        completeness_mm=COMPLETE_MM, edge_mm=EDGE_MM,
        background_level=BACKGROUND_LEVEL, color_max_mm=COLOR_MAX_MM,
        fuse_band="4 x voxel (inside mvs.fuse)",
    )


def main():
    if not MAPS.is_file():
        raise SystemExit(f"Missing {MAPS.relative_to(ROOT).as_posix()}")
    OUT.mkdir(parents=True, exist_ok=True)

    images, cams, truth, box = scene(48, True)
    truth = np.asarray(truth)
    with np.load(MAPS) as data:
        estimate = data["depth"]
        confidence = data["confidence"]
    assert truth.shape == estimate.shape, (truth.shape, estimate.shape)

    # The mask uses the images only; comparing it with the truth is a check.
    foreground = foreground_from_images(images)
    has_depth = np.isfinite(estimate)
    print("Valid estimated depths:", int(has_depth.sum()))
    print("  on background pixels:", int((has_depth & ~foreground).sum()))
    print("Image mask equals true foreground:",
          bool(np.array_equal(foreground, np.isfinite(truth))))

    reference = reference_points(cams)
    print("Reference points on the cube:", len(reference))

    cases = {c[0]: c for c in build_cases(truth, estimate, confidence,
                                          foreground)}
    meshes, metrics, rows = {}, {}, []
    for name, label, depths, weights, voxel in cases.values():
        vertices, faces = fuse(depths, weights, cams, box, voxel=voxel)
        vertices, faces = drop_unused_vertices(vertices, faces)
        save_ply(OUT / f"mesh_{name}.ply", vertices, faces)
        meshes[name] = (vertices, faces)
        rng = np.random.default_rng(SEED)
        metrics[name] = score_mesh(vertices, faces, reference, rng)
        rows.append(dict(case=name, description=label, voxel_mm=voxel * 1000,
                         band_mm=4 * voxel * 1000,
                         input_depths=int(np.isfinite(depths).sum()),
                         **metrics[name]))
        print(name, {k: round(v, 3) for k, v in metrics[name].items()})

    save_figure(OUT / "cube_surfaces.png", "ABC", cases, meshes, metrics)
    save_figure(OUT / "cube_surfaces_extra.png", "DE", cases, meshes, metrics)
    write_metrics(rows, settings_record())


if __name__ == "__main__":
    main()
