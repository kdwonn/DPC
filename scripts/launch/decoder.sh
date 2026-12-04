#!/usr/bin/env bash
# Train the pixel decoder of the 660K DPC-WAM: a diffusion transformer that turns DPC latents into Wan2.2 VAE latents.
# The paper uses it to show predicted latents as images; no table row depends on it.
#
#   bash scripts/launch/decoder.sh [hydra overrides]
#
# 200,000 steps, 8 GPUs, batch 16 per GPU x 2 accumulation steps (256 global). Decode with the EMA weights, the
# custom_checkpoint_0.pkl of the decoder checkpoint.
# Training reads the slow target encoder of the pretrained model, the custom_checkpoint_0.pkl of wam_660k.
# Environment: CKPT_DIR (holds wam_660k/), WAN_VAE, DINOV3_DIR, OXE_ROOT, OXE_STATS, OPENWAM_CKPT, OUTPUT_DIR.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need CKPT_DIR WAN_VAE DINOV3_DIR OXE_ROOT OXE_STATS OPENWAM_CKPT

NUM_GPUS=${NUM_GPUS:-8} bash scripts/train.sh \
  model=zdec_wan22 data=mixture_u80_zdec \
  model.encoder_run_cfg="$CKPT_DIR/wam_660k/.hydra/config.yaml" \
  model.xi_path="$CKPT_DIR/wam_660k/checkpoint-660000/custom_checkpoint_0.pkl" model.vae_path="$WAN_VAE" \
  model.sigma_max=0.6 model.vae_dtype=bfloat16 "model.random_crop_scale=[0.8,1.0]" \
  model.dit.grad_checkpointing=false "model.compile_frozen=[vae,xi]" model.cudnn_benchmark=true \
  data.num_workers=8 data.persistent_workers=false data.val_num_workers=4 data.val_persistent_workers=false \
  data.cpu_decoder_cache=256 data.drop_evicted_video_cache=true data.epoch_size=10000000 \
  optimizer.lr=1.0e-4 "optimizer.betas=[0.9,0.95]" optimizer.weight_decay=0.0 optimizer.backbone_lr_scale=null \
  scheduler=wsd scheduler.warmup_steps=2000 scheduler.decay_start=null scheduler.decay_steps=0 \
  trainer.batch_size=16 trainer.gradient_accumulation_steps=2 trainer.max_steps=200000 \
  trainer.mixed_precision=bf16 trainer.max_grad_norm=1.0 trainer.compile=false \
  trainer.use_ema=true trainer.ema_decay=0.9999 trainer.target_encoder_decay=null \
  trainer.eval_every=5000 trainer.save_every=5000 trainer.log_every=50 trainer.eval_loss_num_batches=16 \
  "trainer.eval_modes=[]" trainer.eval_at_start=true trainer.cka_monitor=false trainer.grad_assertions=false \
  trainer.phase_timers=true trainer.gc_freq=50 trainer.gc_full_every=1000 trainer.gc_stats=true \
  trainer.accelerate_train_shard=false trainer.ddp.broadcast_buffers=false trainer.resume=true \
  trainer.output_dir="$OUT_ROOT" trainer.run_name=decoder trainer.notes=decoder "$@"
