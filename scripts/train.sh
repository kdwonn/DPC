#!/usr/bin/env bash
# Multi-GPU launch via accelerate. Single GPU also works.
#
# Usage:
#   bash scripts/train.sh                              # 1 GPU
#   NUM_GPUS=4 bash scripts/train.sh                   # 4 GPUs
#   NUM_GPUS=4 bash scripts/train.sh trainer.fast_dev_run=true
#
# Multi-node: run once per node with NUM_MACHINES > 1, the same NUM_GPUS (TOTAL
# processes across all nodes), MAIN_PROCESS_IP (node 0's address) and PORT on
# every node, and this node's MACHINE_RANK.
#   NUM_MACHINES=2 MACHINE_RANK=0 MAIN_PROCESS_IP=host0 PORT=29500 NUM_GPUS=16 bash scripts/train.sh
#
# Hydra overrides go after the script name and pass through to train.py.
set -euo pipefail

NUM_GPUS=${NUM_GPUS:-1}
NUM_MACHINES=${NUM_MACHINES:-1}
MULTI_NODE_ARGS=()
if [ "$NUM_MACHINES" -gt 1 ]; then
    # every node must agree on the port, so no random default here
    : "${MACHINE_RANK:?multi-node needs MACHINE_RANK}" "${MAIN_PROCESS_IP:?multi-node needs MAIN_PROCESS_IP}" \
      "${PORT:?multi-node needs an explicit PORT}"
    if [ $((NUM_GPUS % NUM_MACHINES)) -ne 0 ]; then
        echo "NUM_GPUS=$NUM_GPUS (total processes) is not a multiple of NUM_MACHINES=$NUM_MACHINES" >&2
        exit 2
    fi
    # --multi_gpu explicitly: accelerate only auto-enables it when the LOCAL device count is
    # > 1, so with 1 GPU per node it would fall back to simple_launcher and every node would
    # train alone at world 1.
    MULTI_NODE_ARGS=(--multi_gpu --num_machines="$NUM_MACHINES" --machine_rank="$MACHINE_RANK"
                     --main_process_ip="$MAIN_PROCESS_IP" --same_network)
fi
PORT=${PORT:-$(shuf -i 29500-29510 -n 1)}

cd "$(dirname "$0")/.."

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.cache/triton}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# UV_RUN_ARGS: extra `uv run` arguments, for example a dependency-group selection
# (empty = the default group). Word-splitting is intentional.
# shellcheck disable=SC2086
exec uv run ${UV_RUN_ARGS:-} accelerate launch \
    --num_processes="$NUM_GPUS" \
    --main_process_port="$PORT" \
    ${MULTI_NODE_ARGS[@]+"${MULTI_NODE_ARGS[@]}"} \
    train.py "$@"
