"""CEM navigation-planning driver: evaluate a `WorldModelBackend` against the
frozen `navigation_eval.pkl` planning index.

Single process, autoregressive rollout:
    python scripts/plan_nav.py --backend dpc --run-dir <run_dir> \
        --datasets recon --out $OUTPUT_DIR/plan_recon

One-jump rollout (requires a checkpoint with skip_head != none):
    python scripts/plan_nav.py --backend dpc --run-dir <run_dir> --rollout jump \
        --datasets recon --out $OUTPUT_DIR/plan_recon_jump

torchrun (items sharded `rank::world_size`, no padding: every rank does a
disjoint subset, gathered to rank 0 at the end):
    torchrun --nproc_per_node=4 scripts/plan_nav.py --backend dpc \
        --run-dir <run_dir> --rollout jump --datasets recon --out <dir>

The images come from `--data-root` (default `$NAV_ROOT`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.nav import NavPlanningDataset  # noqa: E402
from planning.cem import NWM_ACTION_STATS, NWM_PLAN_HYPERPARAMS, CEMPlanner  # noqa: E402
from planning.costs import parse_cost_kwargs  # noqa: E402
from planning.metrics import evaluate_sample  # noqa: E402

# Per-dataset metric waypoint spacing of the NWM evaluation protocol.
DATASET_SPACING: dict[str, float] = {"recon": 0.25, "sacson": 0.255, "scand": 0.38}

METRIC_KEYS = ("ate", "rpe_trans", "pos_diff_norm", "yaw_diff_norm")


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    """The CLI."""
    ap = argparse.ArgumentParser(
        description=description or __doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--backend", choices=["dpc"], required=True)
    ap.add_argument("--run-dir", default=None, help="dpc backend: Hydra run dir")
    ap.add_argument("--checkpoint", default=None, help="explicit checkpoint dir (default: the latest)")
    ap.add_argument("--ema", action="store_true", help="dpc backend: fold EMA weights")
    ap.add_argument(
        "--datasets", nargs="+", default=["recon"], choices=list(DATASET_SPACING),
        help="one navigation_eval.pkl + CEM (mu, var_scale) hyperparameter set per name",
    )
    ap.add_argument(
        "--data-root", default=os.environ.get("NAV_ROOT"),
        help="parent of <dataset>/<traj>/{t}.jpg + traj_data.pkl (default: $NAV_ROOT)",
    )
    ap.add_argument("--split-root", default="data/nav_splits", help="parent of <dataset>/test/navigation_eval.pkl")
    ap.add_argument("--out", required=True, help="output dir for per_sample.jsonl + results.json")
    ap.add_argument("--num-samples", type=int, default=80, help="CEM N")
    ap.add_argument("--topk", type=int, default=5, help="CEM K")
    ap.add_argument("--repeats", type=int, default=3, help="CEM num_repeat_eval")
    ap.add_argument("--opt-steps", type=int, default=1, help="CEM outer loop iterations")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="cap the (post-shard-independent) flat item list")
    ap.add_argument("--start", type=int, default=0, help="skip flat items with item_seed < start (item_seed/seeding unchanged)")
    ap.add_argument("--num-steps", type=int, default=16, help="dpc backend: Euler steps per block")
    ap.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument(
        "--chunk", type=int, default=120,
        help="backend rollout batch chunk size. NUMERICS-AFFECTING at a fixed seed for the "
        "dpc backend (sample() draws z-noise per call; default 120 >= N=80 = one chunk)",
    )
    ap.add_argument(
        "--allow-partial-index", action="store_true",
        help="plan over whatever index entries are complete on disk (NavPlanningDataset "
        "strict=False); results.json then carries n_index_total/n_dropped, and the means are "
        "NOT comparable to a run over the full index",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--context-size", type=int, default=4)
    ap.add_argument("--len-traj-pred", type=int, default=8)
    ap.add_argument(
        "--action-scales", type=float, nargs=3, default=(1.5, 0.3, 0.35),
        help="physical action scales (forward, left, dyaw)",
    )
    ap.add_argument(
        "--rollout", choices=["ar", "jump"], default="ar",
        help="'ar' is the autoregressive rollout; 'jump' calls model.sample("
        "jump_k=horizon-1) with n_context_blocks=context-size and requires a checkpoint "
        "trained with model.skip_head != 'none'",
    )
    # Optional planning knobs. The defaults reproduce the standard protocol.
    ap.add_argument("--cost", default="l2", help="dpc backend: planning.costs registry name")
    ap.add_argument("--cost-stats", default=None, help="dpc backend: statistics file (.pt) for the costs that need one")
    ap.add_argument(
        "--cost-kw", nargs="*", default=None,
        help="dpc backend: cost kwargs as key=value (pca_white: keep= drop=; rank_mix: a= b= w=)",
    )
    ap.add_argument("--crn", action="store_true", help="dpc backend: common random numbers across candidates")
    ap.add_argument("--tta-hflip", action="store_true", help="dpc backend: average the cost with the mirrored problem (2x rollouts)")
    ap.add_argument("--tau-grid", default=None, choices=["quantile", "shifted_uniform", "uniform"])
    ap.add_argument("--guidance-scale", type=float, default=None, help="dpc backend: history guidance w")
    ap.add_argument("--guidance-mode", default="history", choices=["history", "full"])
    ap.add_argument("--elite-rule", default="topk", choices=["topk", "soft"], help="CEM refit rule (soft = protocol VARIANT)")
    ap.add_argument("--soft-lam", type=float, default=0.3, help="soft rule temperature in units of std(loss)")
    ap.add_argument("--index-file", default="navigation_eval.pkl", help="planning index pickle name under <split-root>/<dataset>/test/")
    ap.add_argument(
        "--sigma-floor", type=float, default=None,
        help="CEM: sigma >= floor * init var_scale after each refit (protocol VARIANT; opt_steps > 1)",
    )
    return ap


def parse_args() -> argparse.Namespace:
    ap = build_parser()
    args = ap.parse_args()
    if not args.data_root:
        ap.error("pass --data-root or set NAV_ROOT (parent of <dataset>/<traj>/)")
    return args


def setup_distributed() -> tuple[int, int, int]:
    """`(rank, world_size, local_rank)` from torchrun env vars; single process if unset."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
    return rank, world_size, local_rank


def build_backend(args: argparse.Namespace):
    if args.backend == "dpc":
        from planning.backends.dpc_backend import DPCBackend

        if args.run_dir is None:
            raise ValueError("--backend dpc requires --run-dir")
        return DPCBackend(
            run_dir=args.run_dir,
            checkpoint=args.checkpoint,
            ema=args.ema,
            device=args.device,
            bf16=args.bf16,
            num_steps=args.num_steps,
            chunk=args.chunk,
            # The same scales/geometry the dataset uses (build_dataset);
            # DPCBackend cross-checks action_scales against the run's cfg.
            action_scales=tuple(args.action_scales),
            n_context_blocks=args.context_size,
            horizon=args.len_traj_pred,
            rollout=args.rollout,
            cost=args.cost,
            cost_stats=args.cost_stats,
            cost_kwargs=parse_cost_kwargs(args.cost_kw),
            crn=args.crn,
            tau_grid=args.tau_grid,
            guidance_scale=args.guidance_scale,
            guidance_mode=args.guidance_mode,
            tta_hflip=args.tta_hflip,
        )
    raise ValueError(f"unknown backend {args.backend!r}")


def build_planner(backend, dataset_name: str, args: argparse.Namespace) -> CEMPlanner:
    hp = NWM_PLAN_HYPERPARAMS[dataset_name]
    return CEMPlanner(
        backend,
        num_samples=args.num_samples,
        topk=args.topk,
        opt_steps=args.opt_steps,
        num_repeat_eval=args.repeats,
        mu=hp["mu"],
        var_scale=hp["var_scale"],
        action_stats=NWM_ACTION_STATS,
        len_traj_pred=args.len_traj_pred,
        device=args.device,
        sigma_floor=args.sigma_floor,
        elite_rule=args.elite_rule,
        soft_lam=args.soft_lam,
    )


def build_dataset(name: str, args: argparse.Namespace) -> NavPlanningDataset:
    entry = {
        "data_folder": str(Path(args.data_root) / name),
        "metric_waypoint_spacing": DATASET_SPACING[name],
    }
    index_pkl = str(Path(args.split_root) / name / "test" / args.index_file)
    return NavPlanningDataset(
        entry,
        index_pkl,
        context_size=args.context_size,
        len_traj_pred=args.len_traj_pred,
        image_size=args.image_size,
        action_scales=tuple(args.action_scales),
        strict=not args.allow_partial_index,
    )


def run_one(
    planner: CEMPlanner, dataset: NavPlanningDataset, local_idx: int, dataset_name: str, seed: int, item_seed: int
) -> dict:
    """One planning-eval item -> a JSON-serializable result row. Seeded purely
    off `(seed, item_seed)` (the item's position in the FULL flat item list,
    not its position within this rank's shard) so results are rank-count
    independent."""
    torch.manual_seed(seed + item_seed)
    sample = dataset[local_idx]
    obs = sample["obs"].unsqueeze(0)
    goal = sample["goal"].unsqueeze(0)
    ctx_action = sample["ctx_action"].unsqueeze(0)

    t0 = time.perf_counter()
    pred_actions, pred_yaw = planner.plan(obs, goal, ctx_action)
    dt = time.perf_counter() - t0

    metrics = evaluate_sample(
        pred_actions[0].detach().cpu().numpy(),
        float(pred_yaw[0].item()),
        sample["gt_actions"].numpy(),
        sample["goal_pos"].numpy(),
    )
    row = {
        "dataset": dataset_name,
        "idx": int(sample["idx"].item()),
        "traj": sample["traj"],
        "curr_time": int(sample["curr_time"].item()),
        "wall_s": dt,
        **metrics,
        # The last CEM iteration's elite costs (K, ascending) + best:
        # cost-scale / elite-spread diagnostics.
        "elite_cost": [float(v) for v in planner.record["elite_cost"][0].tolist()],
        "best_cost": float(planner.record["best_cost"][0]),
    }
    print(f"[plan_nav] {dataset_name}/{row['idx']} traj={row['traj']} {dt:.2f}s ate={row['ate']:.4f}")
    return row


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = setup_distributed()
    if world_size > 1 and str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"

    backend = build_backend(args)
    datasets = {name: build_dataset(name, args) for name in args.datasets}
    planners = {name: build_planner(backend, name, args) for name in args.datasets}

    # One flat list over every dataset's items, in a fixed (dataset order,
    # in-dataset order) sequence — this ordering, NOT the shard, is what
    # `--limit` truncates and what `item_seed` indexes into, so both stay
    # identical no matter how many ranks run.
    flat_items: list[tuple[str, int]] = [
        (name, i) for name in args.datasets for i in range(len(datasets[name]))
    ]
    if args.limit is not None:
        flat_items = flat_items[: args.limit]

    rows = []
    for item_seed, (name, local_idx) in enumerate(flat_items):
        if item_seed < args.start or item_seed % world_size != rank:
            continue
        rows.append(
            run_one(planners[name], datasets[name], local_idx, name, args.seed, item_seed)
        )

    if world_size > 1:
        gathered: list[list[dict]] = [None] * world_size  # type: ignore[list-item]
        torch.distributed.all_gather_object(gathered, rows)
        rows = [r for shard in gathered for r in shard]

    if rank != 0:
        if world_size > 1:
            torch.distributed.barrier()
        return

    seen = set()
    deduped = []
    for r in rows:
        key = (r["dataset"], r["idx"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    rows = deduped

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_sample.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    per_dataset: dict[str, dict] = {}
    for name in args.datasets:
        ds_rows = [r for r in rows if r["dataset"] == name]
        # Index provenance next to the means: a subset mean (n_dropped > 0,
        # only reachable with --allow-partial-index) is not comparable to
        # the full index.
        index_info = {
            "n_index_total": datasets[name].n_index_total,
            "n_dropped": datasets[name].n_dropped,
        }
        if not ds_rows:
            per_dataset[name] = {"count": 0, **index_info}
            continue
        per_dataset[name] = {
            "count": len(ds_rows),
            **index_info,
            **{k: sum(r[k] for r in ds_rows) / len(ds_rows) for k in METRIC_KEYS},
            "wall_s_mean": sum(r["wall_s"] for r in ds_rows) / len(ds_rows),
        }

    results = {
        "args": vars(args),
        "datasets": per_dataset,
        "total_items": len(rows),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'dataset':<10}{'n':>6}{'ate':>10}{'rpe_trans':>12}{'pos_diff':>10}{'yaw_diff':>10}{'wall_s':>10}")
    for name, m in per_dataset.items():
        if m.get("count", 0) == 0:
            print(f"{name:<10}{0:>6}   (no items)")
            continue
        print(
            f"{name:<10}{m['count']:>6}{m['ate']:>10.4f}{m['rpe_trans']:>12.4f}"
            f"{m['pos_diff_norm']:>10.4f}{m['yaw_diff_norm']:>10.4f}{m['wall_s_mean']:>10.2f}"
        )
    print(f"\nwrote {out_dir / 'per_sample.jsonl'} ({len(rows)} rows) + {out_dir / 'results.json'}")

    if world_size > 1:
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
