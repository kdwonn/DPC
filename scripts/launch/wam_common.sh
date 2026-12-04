# shellcheck shell=bash
# Overrides shared by DPC-WAM pretraining and its fine-tunes. Sourced after common.sh.
# 1.5 B parameters: width 1152, 18 heads, 28 layers, DINOv3 ViT-B/16 encoder trained end to end at 0.1x learning rate.
need DINOV3_DIR OXE_ROOT OXE_STATS LANG_CACHE_DIR

WAM_ARGS=(
  data=mixture_u80 model=dpc_wam
  model.size=null ++model.dim=1152 ++model.n_heads=18 ++model.n_layers=28 ++model.ffn_mult=4
  model.encoder.backbone_name=dinov3_vitb16
  model.encoder.backbone_weights="$DINOV3_DIR/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
  model.tau_shift_alpha=18.0 "model.random_crop_scale=[0.8,1.0]" model.use_fa4=true
  model.grad_checkpointing=false model.z_head_grad_checkpointing=false
  model.encoder.backbone_grad_checkpointing=false model.encoder.resampler_grad_checkpointing=false
  data.num_workers=8 data.persistent_workers=false data.val_num_workers=4 data.val_persistent_workers=false
  data.cpu_decoder_cache=256 data.drop_evicted_video_cache=true
  optimizer.lr=1e-4 "optimizer.betas=[0.9,0.95]" optimizer.weight_decay=0.01
  optimizer.zero_wd_on_bias_and_norm=false optimizer.backbone_lr_scale=0.1
  trainer.batch_size=16 trainer.gradient_accumulation_steps=1 trainer.use_ema=false
  trainer.mixed_precision=bf16 trainer.compile=true trainer.max_grad_norm=1.0
  trainer.accelerate_train_shard=false trainer.ddp.broadcast_buffers=false
  trainer.grad_assertions=true trainer.cka_monitor=true trainer.log_backbone_grad_norm=true
  trainer.log_every=50 trainer.phase_timers=true trainer.gc_freq=50 trainer.gc_full_every=1000 trainer.gc_stats=true
  trainer.eval_at_start=true trainer.val_visual_clips=16 trainer.eval_loss_num_batches=16
  trainer.eval_num_batches=4 trainer.eval_num_steps=16 trainer.eval_modes_stride=1
  "trainer.eval_modes=[idm,world_model,open_loop]" trainer.resume=true trainer.output_dir="$OUT_ROOT"
)

# Fine-tunes: weights of the 660K pretrained model, fresh optimizer, cosine schedule, the same slow target encoder decay.
wam_finetune_args() {
  need CKPT_DIR
  WAM_ARGS+=(scheduler=cosine scheduler.end_lr=1e-6 trainer.target_encoder_decay=0.99999
             trainer.init_from="$CKPT_DIR/wam_660k/checkpoint-660000")
}
