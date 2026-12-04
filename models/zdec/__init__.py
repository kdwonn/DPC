"""z → video decoder: a Wan2.2-VAE38 flow-matching DiT conditioned on z from the frozen target encoder ξ.

``dit.ZDecDiT`` is the denoiser, ``frozen`` builds the frozen ξ encoder and VAE, ``decoder.VideoDecoder`` is the
Trainer-facing module (loss, sampler, val decode).
"""
