#!/usr/bin/env bash
# Set up a RoboLab (NVlabs) checkout + venv for DPC sim benchmarking.
#
# RoboLab needs python 3.11 + isaacsim==5.0.0 + isaaclab==2.2.0 (cu128 torch). Up to 0.1.x these are core
# dependencies; from 0.2.0 they come from the isaac50 extra (isaac51 = Isaac Sim 5.1 / Isaac Lab 2.3),
# which cannot coexist with this repo's venv — it gets its own uv-managed venv
# inside its own checkout. The DPC policy runs in THIS repo's venv as a goal
# server (scripts/serve_u80_goals.py); eval/robolab/run_u80.py runs in the RoboLab
# venv and connects to it through eval/robolab/u80_client.py.
#
# Usage:  bash eval/robolab/setup_robolab.sh [target_dir]   # default ~/RoboLab
# Needs:  ~40 GB disk (repo assets ~8 GB + isaacsim pip payload), ffmpeg.
set -euo pipefail

TARGET="${1:-$HOME/RoboLab}"
DPC_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if ! command -v ffmpeg >/dev/null; then
    echo "WARNING: ffmpeg not found — video recording will fail (sudo apt install ffmpeg)"
fi

if [ ! -d "$TARGET/.git" ]; then
    git clone --branch v0.3.2 https://github.com/NVlabs/RoboLab.git "$TARGET"
else
    echo "checkout exists at $TARGET — skipping clone"
fi

cd "$TARGET"
if [ ! -d .venv ]; then
    uv venv --python 3.11
fi
# --inexact keeps packages installed by hand; a plain sync would remove them.
if grep -q '^isaac50 = \[' pyproject.toml; then
    uv sync --extra "${ROBOLAB_ISAAC_EXTRA:-isaac50}" --inexact
else
    uv sync --inexact
fi

# Make the DPC policy client available as policies/dpc inside the checkout
# (so it can be launched like the built-in backends and shows in the dashboard).
# -L catches an existing-but-dangling symlink, which -e alone would follow.
if [ ! -e "$TARGET/policies/dpc" ] && [ ! -L "$TARGET/policies/dpc" ]; then
    ln -s "$DPC_REPO/eval/robolab" "$TARGET/policies/dpc"
    echo "symlinked policies/dpc -> $DPC_REPO/eval/robolab"
fi

# Isaac/Omniverse EULA must be accepted once for non-pytest entry points.
echo
echo "Done. Sanity checks:"
echo "  cd $TARGET && export OMNI_KIT_ACCEPT_EULA=Y"
echo "  .venv/bin/python examples/run_empty.py --headless   # env smoke test, no policy"
echo
echo "Then start the policy server with $DPC_REPO/scripts/serve_u80_goals.py and run"
echo "  $DPC_REPO/eval/robolab/run_u80.py in the RoboLab venv (--help lists the options)."
