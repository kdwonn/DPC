#!/usr/bin/env bash
# Pretrain DPC-WAM on the multi-robot mixture: the 660K base of every row in the manipulation table.
#
#   bash scripts/launch/wam_pretrain.sh <1|2|3|4> [hydra overrides]            run the stages in order
#
# 3 nodes x 8 GPUs, batch 16 per GPU (384 global). On every node set NUM_MACHINES=3, MACHINE_RANK, MAIN_PROCESS_IP and
# PORT. The nodes must share OUTPUT_DIR.
#   stage   steps          target encoder decay   learning rate
#   1       0 - 70K        0.999                  10K warmup, then 1e-4
#   2       70K - 300K     0.9999                 1e-4
#   3       300K - 600K    0.99999                1e-4
#   4       600K - 660K    0.99999                1-sqrt decay to 1e-6
# A stage resumes the full state of the previous one (model, optimizer, target encoder, step). The decay is read from
# the config, not from the checkpoint, so every stage has its own run directory.
# Environment: DINOV3_DIR, OXE_ROOT, OXE_STATS, LANG_CACHE_DIR, OPENWAM_CKPT, OUTPUT_DIR (default outputs).
set -euo pipefail
source "$(dirname "$0")/common.sh"
source scripts/launch/wam_common.sh
need OPENWAM_CKPT
STAGE=${1:-}; shift $(($# < 1 ? $# : 1))
LR_DECAY=(scheduler.decay_start=null scheduler.decay_steps=0)
case $STAGE in
  1) START=0      END=70000  XI=0.999 ;;
  2) START=70000  END=300000 XI=0.9999 ;;
  3) START=300000 END=600000 XI=0.99999 ;;
  4) START=600000 END=660000 XI=0.99999
     LR_DECAY=(scheduler.decay_start=600000 scheduler.decay_steps=60000) ;;
  *) echo "usage: wam_pretrain.sh <1|2|3|4> [hydra overrides]" >&2; exit 2 ;;
esac

NAME=wam_pretrain_stage$STAGE
RUN=$OUT_ROOT/$NAME
if [ "$STAGE" -gt 1 ] && [ ! -d "$RUN/checkpoint-$START" ]; then
  if [ "${MACHINE_RANK:-0}" = 0 ]; then
    PREV=$OUT_ROOT/wam_pretrain_stage$((STAGE - 1))
    [ -f "$PREV/checkpoint-$START/metadata.json" ] || { echo "no complete $PREV/checkpoint-$START" >&2; exit 1; }
    mkdir -p "$RUN"
    cp "$PREV/cka_probe_ref.pt" "$PREV/tap_probe_ref.pt" "$RUN/"   # step-0 encoder features, for the CKA monitor
    cp -rT "$PREV/checkpoint-$START" "$RUN/partial"
    mv -T "$RUN/partial" "$RUN/checkpoint-$START"
  else
    until [ -d "$RUN/checkpoint-$START" ]; do sleep 10; done
  fi
fi

NUM_GPUS=${NUM_GPUS:-24} bash scripts/train.sh "${WAM_ARGS[@]}" \
  data.epoch_size=10000000 \
  scheduler=wsd scheduler.warmup_steps=10000 "${LR_DECAY[@]}" scheduler.decay_shape=1-sqrt scheduler.end_lr=1e-6 \
  trainer.target_encoder_decay=$XI trainer.max_steps=$END trainer.eval_every=10000 trainer.save_every=10000 \
  trainer.run_name=$NAME trainer.notes=$NAME "$@"
