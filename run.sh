#!/usr/bin/env bash
set -euo pipefail

# Always run relative to the project root.
cd -- "$(dirname -- "$0")"

# Use the activated Python environment (override with PYTHON if needed).
PYTHON="${PYTHON:-python}"
export MPLBACKEND=Agg

# 1. Verify the implementation.
echo "[1/6] Running unit tests..."
"$PYTHON" -m pytest tests -q

# 2. Generate the synthetic cube baseline and parameter experiments.
echo "[2/6] Running synthetic cube experiments..."
"$PYTHON" code/main.py --suite --size 48

# 3. Validate cube depth and compare reconstructed cube surfaces.
echo "[3/6] Checking cube depth and fusion..."
"$PYTHON" code/check_cube_depth.py
"$PYTHON" code/compare_cube_surfaces.py

# 4. Download the real dataset if needed and reconstruct the temple.
echo "[4/6] Reconstructing TempleSparseRing..."
"$PYTHON" code/download.py
"$PYTHON" code/main.py \
    --data data/templeSparseRing \
    --box -0.073568 0.021728 -0.012445 0.028855 0.181892 0.062736

# 5. Inspect the temple and evaluate confidence and voxel settings.
echo "[5/6] Running temple inspection and comparative experiments..."
"$PYTHON" code/temple_improvement.py inspect
"$PYTHON" code/temple_improvement.py experiments

# 6. Report generation is separate until code/report.py is updated to
# handle cube_fusion and temple_improvement results.
echo "[6/6] All experiments completed successfully."
echo "See results/ and cube_depth_view_0.png / cube_depth_view_3.png."
echo "The existing report.pdf has not been overwritten."
