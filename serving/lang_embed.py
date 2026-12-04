"""Serving-time instruction embeddings for language-conditioned checkpoints.

Training read the frozen text encoder's states of the episode instruction from
the precomputed cache (``data/lang_cache.py``, built by
``scripts/precompute_lang_embeddings.py``) and fed the model, depending on
``model.lang_cond``:

  * ``adaln``  — ``lang_pooled`` [D] fp16 (masked-mean token state) +
    ``lang_valid`` (False for an empty instruction → the learned null
    condition);
  * ``xattn``  — ``lang_tokens`` [L, D] fp16 (the per-token states, L =
    ``model.lang_max_tokens`` = ``data.lang_tokens``) + ``lang_mask`` [L] +
    ``lang_valid`` (the Wan transition cross-attends the tokens; the null
    condition is all-zero tokens).

A simulator hands the instruction over as *text*, so the same tensors have to
be produced at plan time. :class:`LangEmbedder` does that in two tiers,
memoized per instruction (one memo row = pooled vector + ragged token states):

  1. **cache lookup** by ``lang_key(text)`` across the run's caches (for a
     RoboCasa365 run: ``<lang_cache_dir>/<model_tag>/robocasa365_<split>`` per
     training root, the loader's own naming). The caches cover every training
     instruction; the benchmark's pretrain split samples the same object
     vocabulary, so most episodes hit and no text encoder is loaded at all;
  2. **live fallback** for a miss: the same encoder class (``T5EncoderModel``
     / ``UMT5EncoderModel`` per ``data.lang_cache.text_encoder_class``, fp32 —
     the cache's ``encode_dtype``; bf16 pooled states depend on the padded
     batch), the same ``spiece.model`` tokenizer, the same
     ``max_tokens`` cap, masked-mean pooling, rounded to fp16 like the cache.
     Loaded lazily on the first miss (T5-XXL / umT5-XXL encoder ≈ 4.8 B
     params, 19 GB fp32). ``live="never"`` raises on a miss instead
     (cache-only runs, deterministic and encoder-free).

The token path reproduces the loader's rule (``data.lerobot_robocasa.RoboCasaLang.embed``,
``data.lerobot_mixture``): the cache row holds the states of the tokens at
the CACHE's cap (``meta.max_tokens``, 128: ≤ 127 pieces + EOS); the loader
takes ``token_rows(row)[:L]`` — a plain slice, no EOS re-append past L —
zero-pads to L and marks the first ``len`` slots valid. The live fallback
therefore tokenizes at the cache cap, encodes, keeps the full ragged fp16 row
and slices to L afterwards (the encoder is bidirectional: tokenizing at L
would change every state, not just the tail).

Every instruction's provenance (``cache`` / ``live`` / ``empty``) is kept so a
benchmark can log the hit rate: a high miss rate on the training split means a
formatting difference between the sim's ``get_ep_meta()["lang"]`` and the
dataset strings, not novel objects — worth knowing before trusting the run.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data.lang_cache import (
    LangCache,
    SpmTokenizer,
    lang_key,
    masked_mean_pool,
    model_tag,
    text_encoder_class,
)

_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class LangEmbedder:
    """Instruction text → the loader's language tensors.

    :meth:`embed` gives ``(lang_pooled fp16 [B, D], lang_valid bool [B])``
    (``lang_cond="adaln"``); :meth:`embed_tokens` gives ``(lang_tokens fp16
    [B, L, D], lang_mask bool [B, L], lang_valid bool [B])``
    (``lang_cond="xattn"``). Both share one memo and one provenance count.

    Args:
        cache_dirs: language caches to look up, in priority order (may be
            empty — then everything is encoded live and ``model_name`` is
            required).
        model_name: HF encoder id; defaults to the caches' ``meta.model`` and
            must agree with it when both are given.
        live: ``"auto"`` (encode misses live) or ``"never"`` (raise on a miss).
        device: where the tensors are returned (and the live encoder runs);
            ``cuda`` without a visible CUDA device falls back to ``cpu``.
        live_dtype: encoder compute dtype for the live path (``fp32`` = the
            cache's convention; ``bf16`` halves memory at the cost of exact
            parity).
        max_tokens: tokenizer cap of the live path; defaults to the caches'
            ``max_tokens`` (128). This is the CACHE cap, not the model's
            ``lang_max_tokens`` — see the module docstring.
    """

    def __init__(
        self,
        cache_dirs: Sequence[str | Path],
        *,
        model_name: str | None = None,
        live: str = "auto",
        device: str | torch.device = "cuda",
        live_dtype: str = "fp32",
        max_tokens: int | None = None,
    ) -> None:
        if live not in ("auto", "never"):
            raise ValueError(f"live must be 'auto' or 'never', got {live!r}")
        self.caches: list[LangCache] = [LangCache(d) for d in cache_dirs]
        models = {c.model for c in self.caches}
        dims = {c.dim for c in self.caches}
        if len(models) > 1 or len(dims) > 1:
            raise ValueError(f"language caches disagree on encoder/d_model: {models} / {dims}")
        if model_name is not None and models and model_name not in models:
            raise ValueError(
                f"model_name {model_name!r} != the caches' encoder {models.pop()!r}"
            )
        self.model_name: str | None = model_name or (models.pop() if models else None)
        if self.model_name is None:
            raise ValueError("no language cache given and no model_name — nothing to embed with")
        if not self.caches and live == "never":
            raise ValueError("live='never' with no caches would fail on every instruction")
        self.dim: int | None = dims.pop() if dims else None
        self.max_tokens = int(max_tokens or (max(c.max_tokens for c in self.caches) if self.caches else 128))
        # Token states are available when every cache carries tokens.npy (a
        # live encode always yields them) — what lang_cond="xattn" needs.
        self.has_tokens: bool = all(c.has_tokens for c in self.caches)
        self.live = live
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            print("[lang_embed] no CUDA device visible — language tensors and the live encoder on cpu")
            self.device = torch.device("cpu")
        self.live_dtype = _DTYPES[live_dtype]
        # key -> (pooled fp16 [D], token states fp16 [n, D] or None (pooled-only cache))
        self._memo: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._source: dict[str, str] = {}
        self.stats: Counter[str] = Counter()  # unique instructions by provenance
        self._tok: SpmTokenizer | None = None
        self._enc: Any = None

    # ----------------------------------------------------------------------- #
    @classmethod
    def from_run_cfg(
        cls,
        cfg: Any,
        *,
        cache_dir: str | Path | None = None,
        model_name: str | None = None,
        live: str = "auto",
        device: str | torch.device = "cuda",
        live_dtype: str = "fp32",
    ) -> LangEmbedder:
        """Build from a run's Hydra config the way the training loader did.

        Encoder = ``data.lang_encoder``; cache root = ``data.lang_cache_dir``
        (saved unresolved as ``${oc.env:LANG_CACHE_DIR,null}`` → resolves to
        null on a machine without the variable, hence the ``cache_dir`` override
        and the ``LANG_CACHE_DIR`` fallback); one cache per training root,
        ``robocasa365_<split>`` (split = root basename minus ``pretrain-``),
        FOLLOWED by every sibling cache of the same dataset family
        (``robocasa365_*``, for example the target/evaluation splits, so a
        benchmark on the 50 target tasks hits the cache too; the training
        caches keep lookup priority); else every cache under the
        encoder tag (OXE-mixture runs).
        """
        from omegaconf import OmegaConf

        enc = model_name or OmegaConf.select(cfg, "data.lang_encoder")
        if not enc:
            raise ValueError("run config has no data.lang_encoder — pass model_name / --lang-encoder")
        root = cache_dir or OmegaConf.select(cfg, "data.lang_cache_dir") or os.environ.get("LANG_CACHE_DIR")
        if not root:
            raise ValueError(
                "no language cache dir: data.lang_cache_dir resolved to null — "
                "pass --lang-cache-dir or set LANG_CACHE_DIR"
            )
        tag_dir = Path(str(root)) / model_tag(str(enc))
        dirs: list[Path] = []
        roots = OmegaConf.select(cfg, "data.dataset_path")
        if roots:
            roots = [roots] if isinstance(roots, str) else list(roots)
            for r in roots:
                name = Path(str(r)).name
                split = name[len("pretrain-"):] if name.startswith("pretrain-") else name
                d = tag_dir / f"robocasa365_{split}"
                if (d / "meta.json").is_file():
                    dirs.append(d)
        if dirs and tag_dir.is_dir():
            # siblings of the same family (e.g. robocasa365_target_*), training caches first
            fams = {d.name.split("_", 1)[0] for d in dirs}
            dirs += sorted(
                p for p in tag_dir.iterdir()
                if p not in dirs and p.name.split("_", 1)[0] in fams and (p / "meta.json").is_file()
            )
        if not dirs and tag_dir.is_dir():
            dirs = sorted(p for p in tag_dir.iterdir() if (p / "meta.json").is_file())
        if not dirs and live == "never":
            raise FileNotFoundError(
                f"no language caches under {tag_dir} — run scripts/precompute_lang_embeddings.py "
                f"or pass the right --lang-cache-dir"
            )
        return cls(dirs, model_name=str(enc), live=live, device=device, live_dtype=live_dtype)

    # ----------------------------------------------------------------------- #
    def embed(self, texts: Sequence[str | None]) -> tuple[torch.Tensor, torch.Tensor]:
        """B instruction strings (``None`` / empty = no instruction) →
        ``(lang_pooled fp16 [B, D], lang_valid bool [B])`` on ``device``."""
        keys = self._lookup(texts)
        assert self.dim is not None
        out = np.zeros((len(keys), self.dim), dtype=np.float16)
        valid = np.zeros(len(keys), dtype=bool)
        for i, k in enumerate(keys):
            if k:
                out[i] = self._memo[k][0]
                valid[i] = True
        return torch.from_numpy(out).to(self.device), torch.from_numpy(valid).to(self.device)

    def embed_tokens(
        self, texts: Sequence[str | None], max_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """B instruction strings → ``(lang_tokens fp16 [B, L, D], lang_mask
        bool [B, L], lang_valid bool [B])`` on ``device``, L = ``max_tokens``
        (the model's ``lang_max_tokens`` = training's ``data.lang_tokens``).
        The loader's rule: the cache row's first L token states, zero-padded,
        mask True on the first ``len`` slots; an empty instruction is all
        zeros / all False / invalid."""
        L = int(max_tokens)
        if L <= 0:
            raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
        keys = self._lookup(texts)
        assert self.dim is not None
        out = np.zeros((len(keys), L, self.dim), dtype=np.float16)
        mask = np.zeros((len(keys), L), dtype=bool)
        valid = np.zeros(len(keys), dtype=bool)
        for i, k in enumerate(keys):
            if not k:
                continue
            tok = self._memo[k][1]
            if tok is None:
                raise ValueError(
                    f"no token states for {k[:80]!r}: the language cache it came from is "
                    "pooled-only (no tokens.npy) — recompute it without --pooled-only"
                )
            t = tok[:L]
            out[i, : t.shape[0]] = t
            mask[i, : t.shape[0]] = True
            valid[i] = True
        return (torch.from_numpy(out).to(self.device), torch.from_numpy(mask).to(self.device),
                torch.from_numpy(valid).to(self.device))

    def source(self, text: str | None) -> str:
        """Provenance of an instruction seen by :meth:`embed` /
        :meth:`embed_tokens`: ``cache`` / ``live`` / ``empty`` (or ``unseen``)."""
        key = lang_key(text) if text is not None else ""
        if not key:
            return "empty"
        return self._source.get(key, "unseen")

    def describe(self) -> str:
        n = sum(len(c) for c in self.caches)
        live = ("live fallback " + {v: k for k, v in _DTYPES.items()}[self.live_dtype]) if self.live == "auto" else "cache only"
        tok = " (+ token states)" if self.caches and self.has_tokens else (" (pooled only)" if self.caches else "")
        return f"{self.model_name}: {len(self.caches)} cache dir(s), {n} instructions{tok}; {live}"

    # ----------------------------------------------------------------------- #
    def _lookup(self, texts: Sequence[str | None]) -> list[str]:
        """Keys of ``texts`` (empty for no instruction), every non-empty one
        memoized afterwards — cache rows first, then one live batch for the
        misses."""
        keys = [lang_key(t) if t is not None else "" for t in texts]
        todo = [k for k in dict.fromkeys(keys) if k and k not in self._memo]
        misses: list[str] = []
        for k in todo:
            hit = self._cache_row(k)
            if hit is None:
                misses.append(k)
            else:
                self._remember(k, *hit, source="cache")
        if misses:
            if self.live == "never":
                raise KeyError(
                    f"{len(misses)} instruction(s) not in the language caches and live encoding "
                    f"is off (live='never'); first: {misses[0][:100]!r}"
                )
            for k, (pooled, tokens) in zip(misses, self._encode_live(misses), strict=True):
                self._remember(k, pooled, tokens, source="live")
        if self.dim is None:  # no caches and nothing to encode yet: learn D from the encoder
            self._load_live()
        return keys

    def _remember(self, key: str, pooled: np.ndarray, tokens: np.ndarray | None, *, source: str) -> None:
        self._memo[key] = (
            np.asarray(pooled, dtype=np.float16),
            None if tokens is None else np.asarray(tokens, dtype=np.float16),
        )
        self._source[key] = source
        self.stats[source] += 1

    def _cache_row(self, key: str) -> tuple[np.ndarray, np.ndarray | None] | None:
        for c in self.caches:
            r = c.row(key)
            if r is not None:
                pooled = np.asarray(c.pooled_row(r), dtype=np.float16)
                tokens = np.asarray(c.token_rows(r), dtype=np.float16) if c.has_tokens else None
                return pooled, tokens
        return None

    def _load_live(self) -> None:
        self._tok = SpmTokenizer(self.model_name)
        enc = text_encoder_class(self.model_name).from_pretrained(self.model_name, torch_dtype=self.live_dtype)
        enc = enc.to(self.device).eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        d = int(enc.config.d_model)
        if self.dim is None:
            self.dim = d
        elif d != self.dim:
            raise ValueError(f"live encoder d_model {d} != cache d_model {self.dim}")
        self._enc = enc

    @torch.inference_mode()
    def _encode_live(self, keys: list[str], batch_size: int = 32) -> list[tuple[np.ndarray, np.ndarray]]:
        """``[(pooled fp16 [D], tokens fp16 [n_i, D])]`` per key — the cache
        writer's spelling (``scripts/precompute_lang_embeddings._encode_shard``):
        tokens at the cache cap, masked-mean pooled over the real tokens, the
        ragged real-token states kept, both rounded to fp16."""
        if self._enc is None:
            self._load_live()
        assert self._tok is not None
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for s in range(0, len(keys), batch_size):
            ids, mask = self._tok.batch(keys[s : s + batch_size], self.max_tokens)
            ids, mask = ids.to(self.device), mask.to(self.device)
            h = self._enc(input_ids=ids, attention_mask=mask).last_hidden_state  # [b, L, D]
            pooled = masked_mean_pool(h, mask).to(torch.float16).cpu().numpy()
            h16 = h.to(torch.float16).cpu().numpy()
            lens = mask.sum(1).tolist()
            out.extend((pooled[j], h16[j, : int(lens[j])]) for j in range(len(lens)))
        return out
