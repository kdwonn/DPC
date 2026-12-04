"""Encode every unique instruction of the mixture with a frozen T5 / umT5 encoder.

Writes one ``data.lang_cache`` directory per dataset under
``<out-dir>/<model_tag>/<dataset>/`` (default ``data.lang_cache_dir`` of
``--data-config``, else ``<stats-dir>/lang``);
``data.lerobot_mixture.build_sources(lang_encoder=<model>)`` reads it and the
loader emits ``lang_pooled`` / ``lang_valid`` (+ ``lang_tokens`` / ``lang_mask``
when ``lang_tokens > 0``) per sample.

Texts are exactly the strings the loader can hand out — ``build_sources``'
``_check_lang_coverage`` inputs — normalized by ``lang_key`` (whitespace
collapse):

* episode / task text: every entry of ``meta/tasks.parquet`` (``load_tasks``;
  the legacy per-episode task and the u80 per-row task both index it), or
  ``_mimicgen_task(<hdf5 stem>)`` for MimicGen;
* step text (``action_space: u80``): the canonical cache's step vocabulary
  (``CanonicalCache.steps`` = ``<stats-dir>/canonical/u80/<dataset>/steps.json``;
  RoboCOIN subtask, AgiBot slice), what ``data.language_rows: step`` emits on a
  row with a step label (a row without one falls back to the episode text).

One directory per dataset holds the union, so either ``language_rows`` mode
runs from it; ``meta.json`` counts ``n_episode_texts`` / ``n_step_texts`` /
``n_both``. Empty strings are skipped (the loader marks them
``lang_valid=False``).

    # census: per dataset / family the unique episode + step texts, empties, tokens, storage:
    uv run python scripts/precompute_lang_embeddings.py --data-config mixture_u80 \\
        --model-path $UMT5_DIR --dry-run --report census.json
    # the real thing (fp32 umT5-XXL holds ≈ 23 GB of host RAM per replica while it loads):
    uv run python scripts/precompute_lang_embeddings.py --data-config mixture_u80 \\
        --model-path $UMT5_DIR --gpus 0,1 --skip-existing

``--data-config <name>`` composes ``configs/data/<name>.yaml`` (``mixture_u80``,
the pretraining config: the OXE / RoboCasa / RoboCOIN / AgiBot / AgiBot-dex
roots, ``stats_dir``, ``lang_cache_dir``, ``action_space``, ``datasets``
pretrain_1011, ``lang_encoder`` google/umt5-xxl = ``--model``, and
``lang_tokens``, the loader's per-sample token cap the census counts texts
past); an explicit flag wins.

Resumable (a stopped run continues with the same command with ``--skip-existing``):
each encoder replica writes one part file per dataset (atomically, named by a
digest of the dataset's texts and the encoder settings) and skips the parts it
already has; the parent merges a dataset as soon as all of its parts exist, into
``_tmp/<dataset>`` renamed onto ``<dataset>/`` — a dataset dir is complete or
absent. ``--skip-existing`` keeps a dataset dir only if it serves every text
(same model / max_tokens / encode dtype, tokens present) and raises otherwise;
``--overwrite`` re-encodes exactly the dirs ``--skip-existing`` refuses and keeps
every dir that serves its texts (so a mixture-wide run never replaces
good caches); with neither flag an existing dir is refused. The
next run removes what a stopped one left behind: parts of a dataset whose dir
was renamed into place before they were unlinked, ``_tmp/<dataset>`` and
``_old/<dataset>``.

Encoder identity vs location: ``--model`` is the HF id (``meta.model`` and the
cache tag the loader and serving match on); ``--model-path`` a local checkpoint
dir with the same weights (``config.json`` + ``spiece.model`` + weights), e.g. a
download of ``google/umt5-xxl``. Only ``encoder.*`` and ``shared.*`` are used:
in that repo they sit in shards 1–3, and a directory with those shards, config,
tokenizer and an index trimmed to those keys loads as ``UMT5EncoderModel``. The
Wan directories' ``models_t5_umt5-xxl-enc-bf16.pth`` is a bf16 state dict in
another format and is not a substitute. For T5-XXL, ``DeepFloyd/t5-v1_1-xxl`` is
the encoder-only copy of ``google/t5-v1_1-xxl``.

Pooling: masked mean over ``last_hidden_state`` (EOS included, padding
excluded) — GAM's T5 pooling. Tokens are stored ragged (no padding) so the
cache size is ~n_texts × mean_len × d_model × 2 bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.lang_cache import (  # noqa: E402
    DEFAULT_LANG_ENCODER,
    LangCache,
    SpmTokenizer,
    lang_key,
    masked_mean_pool,
    model_tag,
    resolve_model_type,
    text_encoder_class,
    write_lang_cache,
)
from data.lerobot_mixture import (  # noqa: E402
    DEFAULT_AGIBOT_DEX_SUBDIR,
    DEFAULT_AGIBOT_SUBDIR,
    CanonicalCache,
    _mimicgen_task,
    list_mimicgen_demos,
    load_tasks,
)
from data.oxe_specs import resolve_root, select_specs  # noqa: E402

# Rough T5 SentencePiece rate on these instructions for --dry-run without a
# tokenizer (t5-base: 1.36 pieces / word + 1 EOS).
_PIECES_PER_WORD = 1.36
# <dataset>__<digest>__shard<r>of<n>.npz under <out>/<model_tag>/_parts (dataset names carry dots).
_PART_RE = re.compile(r"^(?P<name>.+)__(?P<digest>[0-9a-f]{12})__shard(?P<rank>\d+)of(?P<n>\d+)\.npz$")


@dataclass
class SpecTexts:
    """One dataset's cache rows: its ``lang_key``'d episode / task and step texts."""

    name: str
    family: str
    episode: list[str]                       # unique non-empty keys, sorted
    step: list[str] = field(default_factory=list)
    n_empty_episode: int = 0                 # empty raw episode texts (MimicGen: per demo)
    n_empty_step: int = 0                    # empty entries of steps.json
    steps_file: str | None = None            # the canonical cache's steps.json, if it has step rows

    @property
    def texts(self) -> list[str]:
        """The cache's row order: the union, sorted."""
        return sorted(set(self.episode) | set(self.step))

    @property
    def n_both(self) -> int:
        return len(set(self.episode) & set(self.step))


def collect_texts(spec, root: Path, stats_dir: Path | None = None, action_space: str = "eef_delta7",
                  out_root: Path | None = None) -> SpecTexts:
    """Everything the loader can hand out for ``spec``: the task table (``load_tasks``;
    MimicGen: ``_mimicgen_task`` per demo file), under u80 the step vocabulary of
    its canonical cache under ``stats_dir`` (``CanonicalCache.steps``, when the cache
    has step rows) — the two ``_check_lang_coverage`` inputs of ``build_sources`` — and
    the per-episode pool ``<out_root>/_pool/<spec>.json`` when one exists
    (``scripts/build_lang_pool.py``, ``data.language_rows=pool``)."""
    if spec.kind == "mimicgen_hdf5":
        raw = [_mimicgen_task(Path(p).stem) for p, _demo, _n in list_mimicgen_demos(root)]
    else:
        raw = list(load_tasks(root).values())
    pool_file = None if out_root is None else Path(out_root) / "_pool" / f"{spec.name}.json"
    if pool_file is not None and pool_file.is_file():
        raw = raw + [t for texts in json.loads(pool_file.read_text())["episodes"].values() for t in texts]
    steps: list[str] = []
    steps_file = None
    if action_space == "u80":
        if stats_dir is None:
            raise ValueError(f"{spec.name}: action_space=u80 needs stats_dir (its canonical cache holds the step texts)")
        cache = CanonicalCache(stats_dir, action_space, spec.name)
        if cache.has_step_rows:
            steps = cache.steps
            steps_file = str(cache.dir / "steps.json")
    ep_keys = [lang_key(t) for t in raw]
    st_keys = [lang_key(t) for t in steps]
    return SpecTexts(
        name=spec.name, family=spec.source,
        episode=sorted({k for k in ep_keys if k}), step=sorted({k for k in st_keys if k}),
        n_empty_episode=sum(1 for k in ep_keys if not k), n_empty_step=sum(1 for k in st_keys if not k),
        steps_file=steps_file,
    )


def approx_tokens(texts: list[str]) -> np.ndarray:
    return np.array([int(round(len(t.split()) * _PIECES_PER_WORD)) + 1 for t in texts], dtype=np.int64)


def compose_data_cfg(name: str) -> dict:
    """``configs/data/<name>.yaml`` through Hydra, resolved (``scripts/verify_oxe_dataloader.py``'s twin)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=[f"data={name}"])
    d = OmegaConf.to_container(cfg.data, resolve=True)
    d.pop("_target_", None)
    return d


def existing_problems(path: Path, st: SpecTexts, args) -> str | None:
    """None when ``path`` holds no cache; ``""`` when it serves every text of ``st`` under
    these encoder settings; else what is wrong with it."""
    if not (path / "meta.json").is_file():
        return None
    try:
        lc = LangCache(path)
    except (OSError, ValueError, KeyError) as e:
        return f"unreadable ({type(e).__name__}: {e})"
    problems = []
    if lc.model != args.model:
        problems.append(f"model {lc.model!r}")
    if lc.max_tokens != args.max_tokens:
        problems.append(f"max_tokens {lc.max_tokens}")
    if lc.meta.get("encode_dtype", args.dtype) != args.dtype:
        problems.append(f"encode_dtype {lc.meta.get('encode_dtype')}")
    if not args.pooled_only and not lc.has_tokens:
        problems.append("pooled-only")
    missing = lc.missing(st.texts)
    if missing:
        problems.append(f"{len(missing)} text(s) missing, e.g. {missing[0][:60]!r}")
    return "; ".join(problems)


def part_digest(texts: list[str], args) -> str:
    """Names a dataset's part files: a resumed run reuses parts only for the same texts and settings."""
    key = {"texts": texts, "model": args.model, "model_path": None if args.model_path is None else str(args.model_path),
           "max_tokens": args.max_tokens, "dtype": args.dtype, "pooled_only": bool(args.pooled_only)}
    return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:12]


def part_path(parts_dir: Path, name: str, digest: str, rank: int, n_shards: int) -> Path:
    return Path(parts_dir) / f"{name}__{digest}__shard{rank}of{n_shards}.npz"


def prune_parts(parts_dir: Path, keep: dict[str, str | None], n_shards: int) -> int:
    """Drop the part files of the selected datasets that a resume cannot use (other texts /
    settings / shard count) and every unfinished ``*.tmp``; ``keep`` = {name: digest} over the
    selected datasets, ``None`` for one whose dir is complete (its parts outlived a run stopped
    between ``write_atomic``'s rename and the unlinks)."""
    n = 0
    if not parts_dir.is_dir():
        return 0
    for p in parts_dir.iterdir():
        m = _PART_RE.match(p.name)
        stale = p.name.endswith(".tmp") or (
            m is not None and m["name"] in keep and (m["digest"] != keep[m["name"]] or int(m["n"]) != n_shards))
        if stale:
            p.unlink()
            n += 1
    return n


def merge_parts(texts: list[str], paths: list[Path], pooled_only: bool) -> tuple[np.ndarray, list | None, int]:
    """The shards' parts of one dataset → ``pooled`` [n, D] fp16, ragged ``tokens``, ``n_truncated``."""
    n = len(texts)
    pooled = None
    tokens: list[np.ndarray] | None = None if pooled_only else [None] * n  # type: ignore[list-item]
    n_trunc = 0
    for p in paths:
        part = np.load(p)
        idx = part["idx"]
        if pooled is None:
            pooled = np.zeros((n, part["pooled"].shape[1]), dtype=np.float16)
        pooled[idx] = part["pooled"]
        n_trunc += int(part["n_trunc"])
        if tokens is not None:
            lens = part["lens"]
            flat = part["tok_flat"]
            off = np.concatenate([[0], np.cumsum(lens)])
            for j, i in enumerate(idx):
                tokens[int(i)] = flat[off[j] : off[j + 1]]
    assert pooled is not None
    if any(t is None for t in (tokens or [])) or (n and not np.isfinite(pooled.astype(np.float32)).all()):
        raise RuntimeError(f"incomplete or non-finite parts: {[p.name for p in paths]}")
    return pooled, tokens, n_trunc


def write_atomic(out_root: Path, name: str, **kw) -> dict:
    """``write_lang_cache`` into ``_tmp/<name>``, then renamed onto ``<name>`` (an existing dir,
    ``--overwrite`` only, is moved to ``_old/<name>`` first and removed after)."""
    tmp = out_root / "_tmp" / name
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    meta = write_lang_cache(tmp, **kw)
    final = out_root / name
    if final.exists():
        old = out_root / "_old" / name
        if old.exists():
            shutil.rmtree(old)
        old.parent.mkdir(parents=True, exist_ok=True)
        os.rename(final, old)
        os.rename(tmp, final)
        shutil.rmtree(old)
    else:
        os.rename(tmp, final)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", default=None,
                    help="configs/data/<name>.yaml (e.g. oxe_u80): roots, stats_dir, lang_cache_dir, action_space "
                         "and datasets from the composed config; explicit flags win")
    ap.add_argument("--oxe-root", type=Path, default=None, help="default the config's, else $OXE_ROOT")
    ap.add_argument("--robocasa-root", type=Path, default=None, help="default $ROBOCASA_ROOT")
    ap.add_argument("--robocoin-root", type=Path, default=None)
    ap.add_argument("--robotwin-root", type=Path, default=None, help="the converted RoboTwin repos (source robotwin)")
    ap.add_argument("--agibot-root", type=Path, default=None, help=f"default <oxe-root>/{DEFAULT_AGIBOT_SUBDIR}")
    ap.add_argument("--agibot-dex-root", type=Path, default=None,
                    help=f"default <oxe-root>/{DEFAULT_AGIBOT_DEX_SUBDIR}")
    ap.add_argument("--stats-dir", type=Path, default=None,
                    help="canonical caches (u80 step texts); default <oxe-root>/_stats")
    ap.add_argument("--out-dir", type=Path, default=None, help="default the config's lang_cache_dir, else <stats-dir>/lang")
    ap.add_argument("--datasets", nargs="+", default=None, help="spec names / groups; default the config's, else gam_all")
    ap.add_argument("--action-space", default=None,
                    help="selects the dataset group; u80 also collects the step texts (default eef_delta7)")
    ap.add_argument("--model", default=None,
                    help=f"HF T5/UMT5 encoder id, default the config's lang_encoder, else {DEFAULT_LANG_ENCODER}: "
                         "the cache tag and meta.model (google-t5/t5-base 768d | "
                         "google/flan-t5-large 1024d | google/t5-v1_1-xl 2048d | google/t5-v1_1-xxl or "
                         "DeepFloyd/t5-v1_1-xxl 4096d | google/umt5-xxl 4096d, the Wan 2.x text encoder)")
    ap.add_argument("--model-path", type=Path, default=None,
                    help="local checkpoint dir of --model (config.json, spiece.model, weights); default the hub cache")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=256)
    # fp32 by default: in bf16 the pooled state of some texts depends on the padded
    # batch it was encoded in; fp32 is batch-invariant. Storage is fp16 either way.
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda", help="single-process device (ignored with --gpus)")
    ap.add_argument("--gpus", default=None,
                    help="comma-separated GPU ids, e.g. 0,1: one encoder replica per GPU, every dataset's texts "
                         "split round-robin across them (parts merged by the parent). fp32 umT5-XXL holds ~23 GB "
                         "of host RAM per replica while it loads")
    ap.add_argument("--pooled-only", action="store_true", help="skip tokens.npy (pooled vectors only)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="keep a dataset dir that serves every text (raises if it does not)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-encode and replace the existing dataset dirs --skip-existing refuses; "
                         "a dir that serves every text is kept")
    ap.add_argument("--dry-run", action="store_true", help="census + storage estimate; no model")
    ap.add_argument("--report", type=Path, default=None, help="write the census as JSON here")
    args = ap.parse_args(argv)
    if args.skip_existing and args.overwrite:
        ap.error("--skip-existing and --overwrite are exclusive")

    cfg = compose_data_cfg(args.data_config) if args.data_config else {}

    def pick(value, key: str, default=None):
        """An explicit flag, else the composed config's value, else ``default``."""
        if value is not None:
            return value
        return cfg[key] if cfg.get(key) is not None else default

    oxe_root = pick(args.oxe_root, "oxe_root", os.environ.get("OXE_ROOT") or None)
    oxe_root = None if oxe_root is None else Path(oxe_root)
    robocasa_root = pick(args.robocasa_root, "robocasa_root", os.environ.get("ROBOCASA_ROOT") or None)
    robocoin_root = pick(args.robocoin_root, "robocoin_root")
    robotwin_root = pick(args.robotwin_root, "robotwin_root")
    agibot_root = pick(args.agibot_root, "agibot_root")
    agibot_dex_root = pick(args.agibot_dex_root, "agibot_dex_root")
    # build_sources' roots (data/lerobot_mixture.py): the AgiBot ones default under oxe_root.
    # A root that is not set is an error only for a dataset that needs it (resolve_root).
    roots = {
        "oxe_root": None if oxe_root is None else str(oxe_root),
        "robocasa_root": None if robocasa_root is None else str(robocasa_root),
        "robocoin_root": None if robocoin_root is None else str(robocoin_root),
        "robotwin_root": None if robotwin_root is None else str(robotwin_root),
        "agibot_root": str(agibot_root or oxe_root / DEFAULT_AGIBOT_SUBDIR) if agibot_root or oxe_root else None,
        "agibot_dex_root": (str(agibot_dex_root or oxe_root / DEFAULT_AGIBOT_DEX_SUBDIR)
                            if agibot_dex_root or oxe_root else None),
    }
    stats_dir = pick(args.stats_dir, "stats_dir", None if oxe_root is None else oxe_root / "_stats")
    if stats_dir is None:
        ap.error("set --stats-dir, or --oxe-root / $OXE_ROOT (default --stats-dir: <oxe-root>/_stats)")
    stats_dir = Path(stats_dir)
    out_dir = Path(pick(args.out_dir, "lang_cache_dir", stats_dir / "lang"))
    action_space = str(pick(args.action_space, "action_space", "eef_delta7"))
    datasets = pick(args.datasets, "datasets", ["gam_all"])
    datasets = [datasets] if isinstance(datasets, str) else list(datasets)
    args.model = str(pick(args.model, "lang_encoder", DEFAULT_LANG_ENCODER))
    # The loader's per-sample token cap (data.lang_tokens; 0 = pooled only): texts past it lose tokens there.
    lang_tokens = int(cfg.get("lang_tokens") or 0)
    out_root = out_dir / model_tag(args.model)
    specs = select_specs(datasets, action_space)

    # ---- census ------------------------------------------------------------ #
    t0 = time.time()
    per = [collect_texts(spec, Path(resolve_root(spec, roots)), stats_dir, action_space, out_root) for spec in specs]
    n_total = sum(len(st.texts) for st in per)
    print(f"[lang] {len(specs)} datasets ({action_space}, stats {stats_dir}), {n_total:,} unique non-empty texts: "
          f"{sum(len(st.episode) for st in per):,} episode + {sum(len(st.step) for st in per):,} step - "
          f"{sum(st.n_both for st in per):,} both (census {time.time() - t0:.1f}s)", flush=True)

    # The tokenizer alone (spiece.model, ~0.8-4.5 MB) gives exact token counts for
    # the dry-run estimate; without it (offline / no sentencepiece) fall back
    # to the measured pieces-per-word rate.
    tokenizer: SpmTokenizer | None = None
    try:
        tokenizer = SpmTokenizer(args.model, path=args.model_path)
    except Exception as e:  # noqa: BLE001
        if not args.dry_run:
            raise
        print(f"[lang] tokenizer unavailable ({type(e).__name__}: {e}); "
              f"estimating {_PIECES_PER_WORD} pieces/word")

    def count_tokens(texts: list[str]) -> np.ndarray:
        if tokenizer is None or not texts:
            return approx_tokens(texts)
        return np.array([len(x) for x in tokenizer.encode(texts)], dtype=np.int64)

    d_model = None
    try:
        _, d_model = resolve_model_type(str(args.model_path or args.model))
    except Exception:  # noqa: BLE001
        d_model = {"t5-base": 768, "t5-large": 1024, "t5-xl": 2048, "t5-xxl": 4096}.get(
            next((k for k in ("t5-xxl", "t5-xl", "t5-large", "t5-base") if k.replace("t5-", "") in args.model), ""), 0
        )

    print(f"[lang] encoder {args.model} (weights {args.model_path or 'hub cache'}) d_model={d_model} "
          f"max_tokens={args.max_tokens} → {out_root}")
    print(f"  {'dataset':<44s} {'family':<10s} {'rows':>7s} {'episode':>7s} {'step':>6s} {'both':>5s} "
          f"{'empty':>9s} {'tok/mean':>8s} {'tok/p99':>7s} {'tok/max':>7s} {'>cap':>5s} {'pooled':>9s} "
          f"{'tokens':>9s}  cache")
    per_tok: dict[str, np.ndarray] = {}
    status: dict[str, str | None] = {}
    rows: list[dict] = []
    for st in per:
        texts = st.texts
        n = count_tokens(texts)
        per_tok[st.name] = n
        capped = np.minimum(n, args.max_tokens)
        status[st.name] = existing_problems(out_root / st.name, st, args)
        s = status[st.name]
        cache_state = "new" if s is None else ("exists" if s == "" else f"exists: {s}")
        row = {"name": st.name, "family": st.family, "n": len(texts), "n_episode_texts": len(st.episode),
               "n_step_texts": len(st.step), "n_both": st.n_both, "n_empty_episode": st.n_empty_episode,
               "n_empty_step": st.n_empty_step, "steps_file": st.steps_file, "tokens": int(capped.sum()),
               "tok_mean": float(n.mean()) if len(n) else 0.0, "tok_p99": float(np.percentile(n, 99)) if len(n) else 0.0,
               "tok_max": int(n.max()) if len(n) else 0, "n_truncated": int((n > args.max_tokens).sum()),
               "n_over_lang_tokens": int((n > lang_tokens).sum()) if lang_tokens > 0 else None,
               "pooled_bytes": len(texts) * (d_model or 0) * 2, "tokens_bytes": int(capped.sum()) * (d_model or 0) * 2,
               "cache": cache_state}
        rows.append(row)
        print(f"  {st.name:<44s} {st.family[:10]:<10s} {row['n']:>7,d} {row['n_episode_texts']:>7,d} "
              f"{row['n_step_texts']:>6,d} {row['n_both']:>5,d} {st.n_empty_episode:>4d}/{st.n_empty_step:<4d} "
              f"{row['tok_mean']:>8.1f} {row['tok_p99']:>7.0f} {row['tok_max']:>7d} {row['n_truncated']:>5d} "
              f"{row['pooled_bytes'] / 1e6:>7.1f}MB {row['tokens_bytes'] / 1e6:>7.1f}MB  {cache_state}")
    fams: dict[str, dict] = {}
    for row in rows:
        f = fams.setdefault(row["family"], {"specs": 0, "n": 0, "n_episode_texts": 0, "n_step_texts": 0, "n_both": 0,
                                            "n_empty_episode": 0, "n_empty_step": 0, "tokens": 0, "n_truncated": 0,
                                            "n_over_lang_tokens": 0, "pooled_bytes": 0, "tokens_bytes": 0,
                                            "existing": 0})
        f["specs"] += 1
        f["existing"] += row["cache"] != "new"
        for k in ("n", "n_episode_texts", "n_step_texts", "n_both", "n_empty_episode", "n_empty_step", "tokens",
                  "n_truncated", "pooled_bytes", "tokens_bytes"):
            f[k] += row[k]
        f["n_over_lang_tokens"] += row["n_over_lang_tokens"] or 0
    print(f"  {'family':<12s} {'specs':>5s} {'rows':>8s} {'episode':>8s} {'step':>7s} {'both':>6s} {'empty':>11s} "
          f"{'tokens':>10s} {'>cap':>5s} {f'>{lang_tokens}':>6s} {'pooled':>8s} {'tokens':>8s} {'exist':>5s}")
    for name, f in fams.items():
        print(f"  {name:<12s} {f['specs']:>5d} {f['n']:>8,d} {f['n_episode_texts']:>8,d} {f['n_step_texts']:>7,d} "
              f"{f['n_both']:>6,d} {f['n_empty_episode']:>5d}/{f['n_empty_step']:<5d} {f['tokens']:>10,d} "
              f"{f['n_truncated']:>5d} {f['n_over_lang_tokens']:>6d} {f['pooled_bytes'] / 1e9:>6.2f}GB "
              f"{f['tokens_bytes'] / 1e9:>6.2f}GB {f['existing']:>5d}")
    tot_tok = sum(r["tokens"] for r in rows)
    tot_trunc = sum(r["n_truncated"] for r in rows)
    if lang_tokens > 0:
        n_over = sum(f["n_over_lang_tokens"] for f in fams.values())
        print(f"[lang] {n_over:,} of {n_total:,} texts ({n_over / max(n_total, 1):.2%}) exceed data.lang_tokens "
              f"{lang_tokens} (the loader truncates their token states; the pooled vector covers up to max_tokens)")
    pooled_gb = n_total * (d_model or 0) * 2 / 1e9
    tokens_gb = tot_tok * (d_model or 0) * 2 / 1e9
    print(f"[lang] TOTAL {n_total:,} texts, {tot_tok:,} tokens (cap {args.max_tokens}, {tot_trunc} truncated); "
          f"storage pooled {pooled_gb:.2f} GB + tokens {tokens_gb:.2f} GB (fp16); token counts "
          f"{'spiece.model' if tokenizer is not None else 'estimated'}")
    if args.report is not None:
        report = {"model": args.model, "model_path": None if args.model_path is None else str(args.model_path),
                  "d_model": d_model, "max_tokens": args.max_tokens, "action_space": action_space,
                  "datasets": datasets, "stats_dir": str(stats_dir), "out_root": str(out_root), "roots": roots,
                  "lang_tokens": lang_tokens,
                  "token_counts": "spiece" if tokenizer is not None else "estimate",
                  "total": {"specs": len(rows), "n": n_total, "tokens": tot_tok, "n_truncated": tot_trunc,
                            "pooled_bytes": int(n_total * (d_model or 0) * 2),
                            "tokens_bytes": int(tot_tok * (d_model or 0) * 2)},
                  "families": fams, "specs": rows}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[lang] census → {args.report}")
    if args.dry_run:
        return

    # ---- existing dataset dirs ---------------------------------------------- #
    # --overwrite replaces only what --skip-existing refuses: a dir that serves every text
    # is never re-encoded by a mixture-wide run.
    refused: list[str] = []
    todo: list[SpecTexts] = []
    for st in per:
        s = status[st.name]
        if s is None or (s and args.overwrite):
            todo.append(st)
        elif s == "" and (args.skip_existing or args.overwrite):
            print(f"[lang] {st.name}: exists and serves all {len(st.texts):,} texts, kept", flush=True)
        else:
            refused.append(st.name)
    if refused:
        stale = [name for name in refused if status[name]]
        raise SystemExit(f"[lang] {len(refused)} existing dataset dir(s) under {out_root} refused:\n  "
                         + "\n  ".join(f"{name}: {status[name] or 'exists, serves every text'}"
                                        for name in refused[:20])
                         + "\n--skip-existing keeps the dirs that serve every text"
                         + (f"; re-encode the {len(stale)} that do not with --datasets {' '.join(stale)} "
                            "--overwrite (it never replaces a dir that serves every text)" if stale else ""))

    # ---- encode + merge ------------------------------------------------------ #
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else None
    n_shards = len(gpus) if gpus else 1
    parts_dir = out_root / "_parts"
    pending = {st.name: (st, part_digest(st.texts, args)) for st in todo}
    if pending:
        parts_dir.mkdir(parents=True, exist_ok=True)
    n_pruned = prune_parts(parts_dir, {st.name: pending[st.name][1] if st.name in pending else None for st in per},
                           n_shards)
    # A run stopped inside write_atomic leaves _tmp/<name> (mid-write) or _old/<name> (mid-swap
    # under --overwrite, the replaced dir); a pending dataset is re-merged from its parts anyway.
    for st in per:
        for d in (out_root / "_tmp" / st.name, out_root / "_old" / st.name):
            if d.is_dir():
                shutil.rmtree(d)
                n_pruned += 1
    if n_pruned:
        print(f"[lang] removed {n_pruned} part file(s) / dir(s) an earlier run left behind", flush=True)
    grand = {"n": 0, "tokens": 0, "written": []}

    def merge_ready() -> None:
        """Merge + atomically write every pending dataset whose parts are all there."""
        nonlocal d_model
        for name in list(pending):
            st, digest = pending[name]
            paths = [part_path(parts_dir, name, digest, r, n_shards) for r in range(n_shards)]
            if not all(p.is_file() for p in paths):
                continue
            pooled, tokens, n_trunc = merge_parts(st.texts, paths, args.pooled_only)
            d_model = int(pooled.shape[1])
            meta = write_atomic(
                out_root, name, keys=st.texts, pooled=pooled, tokens=tokens, model=args.model,
                max_tokens=args.max_tokens, n_truncated=n_trunc,
                extra={"d_model": d_model, "n_empty": st.n_empty_episode, "dataset": name, "encode_dtype": args.dtype,
                       "n_shards": n_shards, "n_episode_texts": len(st.episode), "n_step_texts": len(st.step),
                       "n_both": st.n_both, "n_empty_step": st.n_empty_step, "steps_file": st.steps_file,
                       "model_path": None if args.model_path is None else str(args.model_path)},
            )
            for p in paths:
                p.unlink()
            pending.pop(name)
            grand["n"] += int(meta["n"])
            grand["tokens"] += int(meta["n_tokens"])
            grand["written"].append(name)
            size_mb = sum(f.stat().st_size for f in (out_root / name).iterdir()) / 1e6
            print(f"[lang] {name:<44s} n={meta['n']:>8,d} (episode {len(st.episode):,d} step {len(st.step):,d}) "
                  f"tokens={meta['n_tokens']:>9,d} trunc={n_trunc} {size_mb:8.1f} MB", flush=True)

    merge_ready()                                  # parts left complete by a stopped run
    work = [(name, st.texts, per_tok[name], digest) for name, (st, digest) in pending.items()]
    t_enc = time.time()
    if work and gpus is None:
        _encode_shard(0, [args.device], args.model, args.model_path, args.dtype, work, args.max_tokens,
                      args.batch_size, args.pooled_only, str(parts_dir), 1, on_part=merge_ready)
    elif work:
        # One encoder replica per GPU; each takes every n-th text of every
        # dataset (round-robin, so the shards balance within ~1 text) and writes
        # a part file per dataset, merged here as soon as all n parts exist. The
        # checkpoint read is shared through the page cache, so the replicas load
        # in parallel.
        import torch.multiprocessing as mp

        ctx = mp.spawn(_encode_shard, nprocs=n_shards, join=False,
                       args=(gpus, args.model, args.model_path, args.dtype, work, args.max_tokens, args.batch_size,
                             args.pooled_only, str(parts_dir), n_shards))
        while not ctx.join(timeout=10):
            merge_ready()
    merge_ready()
    if pending:
        raise RuntimeError(f"[lang] {len(pending)} dataset(s) still lack parts after the encode: {list(pending)[:10]}")
    enc_s = time.time() - t_enc
    for d in (parts_dir, out_root / "_tmp", out_root / "_old"):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    print(f"[lang] DONE {len(grand['written'])} dataset(s) written, {grand['n']:,} texts / {grand['tokens']:,} "
          f"tokens in {enc_s:.1f}s on {n_shards} device(s) ({grand['n'] / max(enc_s, 1e-6):.0f} texts/s); "
          f"{len(per) - len(todo)} kept; cache root {out_root}", flush=True)
    summary = {"model": args.model, "model_path": None if args.model_path is None else str(args.model_path),
               "d_model": d_model, "max_tokens": args.max_tokens, "encode_dtype": args.dtype,
               "action_space": action_space, "stats_dir": str(stats_dir), "n_texts": n_total,
               "n_written": grand["n"], "n_tokens_written": grand["tokens"], "encode_seconds": round(enc_s, 1),
               "devices": gpus or [args.device], "datasets": [st.name for st in per], "written": grand["written"]}
    tmp = out_root / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out_root / "summary.json")


def _save_part(path: Path, **arrays) -> None:
    """``np.savez`` to ``<path>.tmp``, renamed onto ``path``: the parent never reads half a part."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _encode_shard(rank: int, gpus: list, model_name: str, model_path: Path | None, dtype_name: str, work: list,
                  max_tokens: int, batch_size: int, pooled_only: bool, parts_dir: str, n_shards: int,
                  on_part=None) -> None:
    """Encode texts ``[rank::n_shards]`` of every dataset on ``gpus[rank]`` and
    write ``part_path(parts_dir, dataset, digest, rank, n_shards)`` (idx, pooled,
    n_trunc, and the ragged tokens as tok_flat + lens). A part that already exists
    (a stopped run) is kept, and a shard with nothing left loads no model. Runs
    in a spawned process under ``--gpus`` (or in-process for a single device,
    calling ``on_part`` after every part)."""
    import torch

    mine_work = [w for w in work if not part_path(Path(parts_dir), w[0], w[3], rank, n_shards).is_file()]
    dev = gpus[rank]
    device = f"cuda:{dev}" if isinstance(dev, int) else str(dev)
    tag = f"[lang][shard {rank}/{n_shards} {device}]"
    if len(mine_work) < len(work):
        print(f"{tag} {len(work) - len(mine_work)} of {len(work)} part(s) already written, kept", flush=True)
    if not mine_work:
        return
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    if dtype_name == "fp32":
        # IEEE fp32 matmuls, as the released caches were encoded. Some containers set
        # TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which starts torch at matmul precision "high" (TF32) and
        # changes the token states visibly. Set per process (spawned replicas do not inherit the
        # parent's setting).
        torch.set_float32_matmul_precision("highest")
    tokenizer = SpmTokenizer(model_name, path=model_path)
    t_load = time.time()
    # UMT5 (e.g. google/umt5-xxl, the Wan 2.x text encoder): per-layer relative
    # attention bias, different weight keys from T5 — needs its own encoder
    # class (data.lang_cache.text_encoder_class, shared with the serving-time
    # live fallback). EncoderModel classes have no decoder submodule, so the
    # ~26 GB of decoder.* weights in the checkpoint's enc-dec shards are read
    # off disk (transient, per shard) and dropped as "unexpected keys".
    src = str(model_path or model_name)
    encoder_cls = text_encoder_class(src)
    model = encoder_cls.from_pretrained(src, torch_dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{tag} loaded encoder: {n_params / 1e9:.2f} B params, {dtype}, {time.time() - t_load:.1f}s; fp32 matmul "
          f"precision {torch.get_float32_matmul_precision()} (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="
          f"{os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'unset')})", flush=True)
    d_model = int(model.config.d_model)
    for name, texts, ntok, digest in mine_work:
        t1 = time.time()
        mine = np.arange(len(texts))[rank::n_shards]
        # Length-sorted batches: minimal padding, ~2x fewer padded tokens.
        order = mine[np.argsort(ntok[mine], kind="stable")[::-1]] if len(mine) else mine
        pooled = np.zeros((len(order), d_model), dtype=np.float16)
        toks: list[np.ndarray] = []
        n_trunc = 0
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s : s + batch_size]
                ids, mask = tokenizer.batch([texts[i] for i in idx], max_tokens)
                n_trunc += int((ntok[idx] > max_tokens).sum())
                ids = ids.to(device)
                mask = mask.to(device)
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state  # [b, L, D]
                pool = masked_mean_pool(h, mask)  # the cache's convention (data/lang_cache.py)
                pooled[s : s + len(idx)] = pool.to(torch.float16).cpu().numpy()
                if not pooled_only:
                    lens = mask.sum(1).tolist()
                    h16 = h.to(torch.float16).cpu().numpy()
                    toks.extend(h16[j, : int(lens[j])] for j in range(len(idx)))
        out = {"idx": order, "pooled": pooled, "n_trunc": np.int64(n_trunc)}
        if not pooled_only:
            out["lens"] = np.array([t.shape[0] for t in toks], dtype=np.int64)
            out["tok_flat"] = np.concatenate(toks, 0) if toks else np.zeros((0, d_model), dtype=np.float16)
        _save_part(part_path(Path(parts_dir), name, digest, rank, n_shards), **out)
        dt = time.time() - t1
        print(f"{tag} {name:<44s} n={len(order):>7,d} {dt:6.1f}s ({len(order) / max(dt, 1e-6):6.0f} texts/s)",
              flush=True)
        if on_part is not None:
            on_part()


if __name__ == "__main__":
    main()
