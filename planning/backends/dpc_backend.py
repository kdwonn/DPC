"""DPC world-model planning backend: latent-space CEM rollout scored against
an encoded goal frame.

Construction mirrors `serving/dpc_policy.py` (Hydra run dir ->
`.hydra/config.yaml` + `model.safetensors` loaded strict, optional EMA fold
via `custom_checkpoint_0.pkl`) or accepts a pre-instantiated `(model, cfg)`
pair. `rollout_cost` is by default the mean latent L2 between the
rolled-out final predicted frame (`z_pred[:, -1]`) and the goal's own
encoding, both in the encoder's raw `z_clean` space — no decoder.

`rollout` selects the rollout inside `model.sample()`: "ar" (default) is the
autoregressive rollout; "jump" is one skip-head integration straight to the
final predicted frame (`model.sample(jump_k=horizon-1)`), much cheaper and
requiring a `skip_head != "none"` checkpoint. Both read the same
`z_pred[:, T-1]` index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig
from utils.checkpoint import load_run_config

from planning.backends.base import WorldModelBackend
from planning.cem import NWM_ACTION_STATS, nwm_candidates_to_body_frame, unnormalize_data
from planning.costs import POPULATION_COSTS, CostFn, load_cost_stats, make_cost
from serving.dpc_policy import pick_checkpoint


class DPCBackend(WorldModelBackend):
    """DPC world-model CEM backend.

    Args:
        run_dir: Hydra run dir with `.hydra/config.yaml` + `checkpoint-*/`
            (mutually exclusive with `model`/`cfg`).
        checkpoint: explicit checkpoint dir (default: latest complete, via
            `serving.dpc_policy.pick_checkpoint`). Ignored with `model`/`cfg`.
        model, cfg: a pre-instantiated `(DPCModel, DictConfig)` pair — the
            test-construction path; `run_dir` must be `None` when given.
        ema: fold EMA weights (`custom_checkpoint_0.pkl`) into the model.
            Ignored with `model`/`cfg` (the caller owns those weights).
        device: torch device for the model and every tensor this backend builds.
        bf16: run `model.sample()` under `torch.autocast(..., bfloat16)`.
        num_steps: Euler steps per denoised block (`model.sample`'s `num_steps`).
        n_context_blocks: H, observed context blocks pinned at
            `z_clean[:, :H]` / `action[:, :H-1]` (4 context frames,
            3 context actions between them).
        chunk: max `B*N` rows rolled through one `model.sample` call.
        action_scales: physical action scales; divides the body-frame
            candidate actions (matches `data.nav.body_frame_actions`'s own
            `/ action_scales`). With `run_dir`, must equal the trained run's
            `cfg.data.action_scales` when that key exists (raises otherwise —
            context rows and planned rows would be in different units).
        action_stats: NWM min-max xy stats used to unnormalize `deltas`' xy
            before `nwm_candidates_to_body_frame`.
        horizon: predicted frames — assert-only (`model.num_frames ==
            n_context_blocks + horizon`) and the expected `deltas` step count.
        rollout: "ar" (default) is the autoregressive rollout,
            `model.sample(..., num_blocks=horizon)`. "jump" calls
            `model.sample(..., jump_k=horizon-1)` instead: one skip-head
            Euler integration straight from block `n_context_blocks` to
            block `n_context_blocks + horizon - 1` (== `T-1`, the same frame
            index the "ar" branch reads its cost from). Requires a model
            trained with `skip_head != "none"` — checked at construction
            (before any encode / rollout work), not only in `model.sample`.
            "jump" composes with `crn` / `tau_grid` / `cost` / `tta_hflip`;
            `guidance_scale` is rejected by `model.sample(jump_k=)`.
        cost: `planning.costs` registry name (default `"l2"`). `cost_stats`
            (path or dict, see `planning/costs.py`) and `cost_kwargs`
            are forwarded to `planning.costs.make_cost`.
        crn: common random numbers — one z-init noise draw per `sample()`
            call, expanded over that call's rows (identical noise across
            candidates; independent across repeats/chunks). `False` keeps
            the per-row `randn_like` draw.
        tau_grid, guidance_scale, guidance_mode: forwarded to `model.sample`.
        tta_hflip: horizontal-flip test-time augmentation:
            every candidate is also rolled out on the mirrored problem
            (frames flipped left-right, context actions and candidates with
            `left`/`dyaw` negated — the training loader's hflip law) and the
            two costs are averaged. Doubles rollouts. `encode_goal` then
            returns `(z_goal, z_goal_flipped)`; `rollout_latents` and the
            capture hook keep the UN-flipped rollout only.
    """

    def __init__(
        self,
        run_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
        model: torch.nn.Module | None = None,
        cfg: DictConfig | None = None,
        *,
        ema: bool = False,
        device: str | torch.device = "cuda",
        bf16: bool = True,
        num_steps: int = 16,
        n_context_blocks: int = 4,
        chunk: int = 120,
        action_scales: tuple[float, float, float] = (1.5, 0.3, 0.35),
        action_stats: dict[str, torch.Tensor] = NWM_ACTION_STATS,
        horizon: int = 8,
        rollout: str = "ar",
        cost: str = "l2",
        cost_stats: str | Path | dict[str, Any] | None = None,
        cost_kwargs: dict[str, Any] | None = None,
        crn: bool = False,
        tau_grid: str | None = None,
        guidance_scale: float | None = None,
        guidance_mode: str = "history",
        tta_hflip: bool = False,
    ) -> None:
        if rollout not in ("ar", "jump"):
            raise ValueError(f"rollout must be 'ar' or 'jump', got {rollout!r}")
        self.rollout = rollout
        self.device = torch.device(device)
        if run_dir is not None:
            if model is not None or cfg is not None:
                raise ValueError("pass either run_dir or (model, cfg), not both")
            import hydra.utils
            from safetensors.torch import load_file

            run_dir = Path(run_dir).resolve()
            cfg_path = run_dir / ".hydra" / "config.yaml"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"{cfg_path} not found — pass a Hydra run dir")
            # NOTE: never resolve the full config — trainer.run_name uses the
            # Hydra-only ${now:} resolver (dpc_policy.py precedent). Subtree
            # access (cfg.model) is safe.
            cfg = load_run_config(cfg_path)
            cfg_scales = cfg.data.get("action_scales") if "data" in cfg else None
            if cfg_scales is not None:
                cfg_scales = tuple(float(v) for v in cfg_scales)
                want = tuple(float(v) for v in action_scales)
                if len(cfg_scales) != len(want) or any(
                    abs(a - b) > 1e-9 for a, b in zip(cfg_scales, want, strict=True)
                ):
                    raise ValueError(
                        f"action_scales {want} != the run's cfg.data.action_scales "
                        f"{cfg_scales} ({cfg_path}) — pass the trained run's scales"
                    )
            ckpt = Path(checkpoint) if checkpoint else pick_checkpoint(run_dir)
            model = hydra.utils.instantiate(cfg.model)
            state = load_file(ckpt / "model.safetensors")
            model.load_state_dict(state, strict=True)
            if ema:
                ema_path = ckpt / "custom_checkpoint_0.pkl"
                if not ema_path.is_file():
                    raise FileNotFoundError(f"ema requested but {ema_path} does not exist")
                ema_sd = torch.load(ema_path, map_location="cpu", weights_only=False)
                model.load_state_dict(
                    {k[len("module."):]: v for k, v in ema_sd.items() if k != "n_averaged"},
                    strict=True,
                )
            self.run_dir: Path | None = run_dir
            self.checkpoint_dir: Path | None = ckpt
        elif model is not None and cfg is not None:
            self.run_dir = None
            self.checkpoint_dir = None
        else:
            raise ValueError("must pass either run_dir or both (model, cfg)")

        self.cfg = cfg
        self.ema = bool(ema)
        self.model = model.eval().to(self.device)

        self.bf16 = bool(bf16)
        self.num_steps = int(num_steps)
        self.n_context_blocks = int(n_context_blocks)
        self.chunk = int(chunk)
        self.horizon = int(horizon)
        if self.model.num_frames != self.n_context_blocks + self.horizon:
            raise ValueError(
                f"model.num_frames={self.model.num_frames} != "
                f"n_context_blocks({self.n_context_blocks}) + horizon({self.horizon})"
            )
        if self.model.action_dim != 3:
            raise ValueError(f"dpc backend requires action_dim=3, got {self.model.action_dim}")
        if self.model.action_chunk_size != 1:
            raise ValueError(
                f"dpc backend requires action_chunk_size=1, got {self.model.action_chunk_size}"
            )
        model_skip_head = getattr(self.model, "skip_head", "none")
        if self.rollout == "jump" and model_skip_head == "none":
            # Fail here, not minutes later inside the first rollout_cost call
            # (after the model load, the index and the goal encode).
            raise ValueError(
                "rollout='jump' requires a checkpoint trained with "
                f"model.skip_head != 'none' (this one has skip_head={model_skip_head!r})"
            )

        self.action_scales = torch.as_tensor(
            action_scales, dtype=torch.float32, device=self.device
        )
        self.action_stats = {
            k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for k, v in action_stats.items()
        }

        self.cost_name = str(cost)
        self.cost_kwargs = dict(cost_kwargs or {})
        stats = cost_stats if isinstance(cost_stats, dict) or cost_stats is None else load_cost_stats(cost_stats)
        self.cost_stats_path = None if isinstance(cost_stats, dict) else cost_stats
        self.cost_fn: CostFn = make_cost(self.cost_name, stats, **self.cost_kwargs)
        self.crn = bool(crn)
        self.tau_grid = tau_grid
        self.guidance_scale = None if guidance_scale is None else float(guidance_scale)
        self.guidance_mode = str(guidance_mode)
        self.tta_hflip = bool(tta_hflip)
        # hflip law on (forward, left, dyaw) body-frame rows AND on the CEM's
        # fixed-frame (dx, dy, dyaw) deltas: mirror y and yaw. Valid on the
        # normalized dy because NWM_ACTION_STATS' y range is symmetric.
        self._mirror = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32, device=self.device)
        # Optional capture hook: when a list, every
        # `rollout_cost` call appends {"latents": [rows, N_tok, D] fp32 cpu,
        # "costs": [rows] fp32 cpu, "deltas": [B, N, H, 3] cpu} — the
        # last-frame latents of that call's rows, in row order: exactly what
        # the CEM scored (same call, same noise).
        self.capture: list[dict[str, torch.Tensor]] | None = None

    @property
    def name(self) -> str:
        return "dpc"

    @torch.no_grad()
    def encode_context(self, obs: torch.Tensor) -> torch.Tensor:
        """`[B, n_context_blocks, 3, S, S]` uint8 context frames -> `[B, n_context_blocks, N_tok, D]`.

        Encoded under the same bf16 autocast policy as `rollout_cost`'s
        `sample()` call (`serving/dpc_policy.py._encode` parity), so the
        encoder and the transition run at the same precision.
        """
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            return self.model.encoder([obs.to(self.device)])

    @torch.no_grad()
    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        """`[B, 1, 3, S, S]` (or `[B, 3, S, S]`, base.py) uint8 goal frame -> `[B, N_tok, D]`.
        Same bf16 policy as `encode_context`."""
        if goal.ndim == 4:
            goal = goal.unsqueeze(1)
        if goal.ndim != 5 or goal.shape[1] != 1:
            raise ValueError(
                f"encode_goal expects [B, 1, 3, S, S] or [B, 3, S, S], got {tuple(goal.shape)}"
            )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            z = self.model.encoder([goal.to(self.device)])  # [B, 1, N_tok, D]
            if self.tta_hflip:
                zf = self.model.encoder([goal.to(self.device).flip(-1)])
                return z[:, 0], zf[:, 0]
        return z[:, 0]

    def build_action_tensor(self, ctx_action: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        """`[B, n_context_blocks-1, 3]` scaled body-frame context steps + `[B, N, H, 3]`
        NWM `deltas` -> `[B*N, n_context_blocks-1+H, 3]` model action rows.

        Unnormalize xy (`action_stats`, waypoint units),
        convert to body frame (`nwm_candidates_to_body_frame`, per candidate —
        the function is rank-agnostic, every reduction runs on the horizon
        axis), divide by the same physical `action_scales` the training loader
        used, prepend `ctx_action`. Row `b*N + n` is candidate `n` of
        trajectory `b`; deterministic.
        """
        B, N = deltas.shape[:2]
        deltas = deltas.to(self.device).float()
        ctx_action = ctx_action.to(self.device).float()
        unnorm = torch.cat(
            [unnormalize_data(deltas[..., :2], self.action_stats), deltas[..., 2:]], dim=-1
        )  # [B, N, H, 3] waypoint-unit xy + dyaw (fixed initial frame)
        body = nwm_candidates_to_body_frame(unnorm) / self.action_scales  # [B, N, H, 3]
        ctx_exp = ctx_action[:, None].expand(-1, N, -1, -1)  # [B, N, n_ctx-1, 3]
        return torch.cat([ctx_exp, body], dim=2).reshape(B * N, -1, 3)

    @torch.no_grad()
    def rollout_cost(
        self,
        obs: torch.Tensor,
        ctx_action: torch.Tensor | None,
        deltas: torch.Tensor,
        goal_enc: Any,
    ) -> torch.Tensor:
        """base.py contract. NOTE `chunk` is numerics-affecting at a fixed seed:
        `model.sample` draws its z-noise with `randn_like` per call, so rows
        past the first chunk get different noise under a different `chunk`
        (`randn(80, ...)` != `cat(randn(40, ...), randn(40, ...))`). The
        default `chunk=120 >= N=80` keeps a call single-chunk; `--chunk` is
        recorded in `results.json` for that reason."""
        if ctx_action is None:
            raise ValueError("dpc backend requires ctx_action (context body-frame steps)")
        B, N, H_pred = deltas.shape[:3]
        if H_pred != self.horizon:
            raise ValueError(f"deltas horizon {H_pred} != backend horizon {self.horizon}")
        if obs.shape[0] != B or obs.shape[1] != self.n_context_blocks:
            raise ValueError(
                f"obs shape {tuple(obs.shape)} inconsistent with deltas batch {B} / "
                f"n_context_blocks {self.n_context_blocks}"
            )
        if ctx_action.shape[0] != B or ctx_action.shape[1] != self.n_context_blocks - 1:
            raise ValueError(
                f"ctx_action shape {tuple(ctx_action.shape)} != [B={B}, "
                f"n_context_blocks-1={self.n_context_blocks - 1}, 3]"
            )

        self._check_chunk(B * N)
        if self.tta_hflip:
            if not (isinstance(goal_enc, (tuple, list)) and len(goal_enc) == 2):
                raise ValueError("tta_hflip: goal_enc must be the (z_goal, z_goal_flipped) pair from encode_goal")
            z_goal, z_goal_f = goal_enc
        else:
            z_goal, z_goal_f = goal_enc, None
        costs, cap_rows = self._rollout_costs_one_view(obs, ctx_action, deltas, z_goal, capture=self.capture is not None)
        if self.capture is not None:
            self.capture.append({"latents": cap_rows, "costs": costs.clone(), "deltas": deltas.detach().cpu()})
        if self.tta_hflip:
            costs_f, _ = self._rollout_costs_one_view(
                obs.flip(-1), ctx_action.to(self.device).float() * self._mirror,
                deltas.to(self.device).float() * self._mirror, z_goal_f, capture=False,
            )
            costs = 0.5 * (costs + costs_f)
        return costs.view(B, N)

    def _rollout_costs_one_view(
        self, obs: torch.Tensor, ctx_action: torch.Tensor, deltas: torch.Tensor, z_goal: Any, capture: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The `rollout_cost` body for one view of the problem:
        `(costs [B*N] cpu fp32, captured latents [B*N, N_tok, D] cpu or None)`."""
        B, N = deltas.shape[:2]
        action = self.build_action_tensor(ctx_action, deltas)  # [B*N, n_action_steps, 3]

        z_ctx = self.encode_context(obs)  # [B, n_context_blocks, N_tok, D]
        N_tok, D = z_ctx.shape[-2:]
        z_ctx_exp = (
            z_ctx.unsqueeze(1)
            .expand(-1, N, -1, -1, -1)
            .reshape(B * N, self.n_context_blocks, N_tok, D)
        )
        z_goal = z_goal.to(self.device)  # [B, N_tok, D]
        z_goal_exp = z_goal.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, N_tok, D)

        total = B * N
        costs = torch.empty(total, dtype=torch.float32)
        cap = [] if capture else None
        for start, end, z_pred_last in self._iter_chunks(z_ctx_exp, action, total):
            c = self.cost_fn(z_pred_last, z_goal_exp[start:end].float())
            costs[start:end] = c.detach().to("cpu", torch.float32)
            if cap is not None:
                cap.append(z_pred_last.detach().to("cpu", torch.float32))
        return costs, (torch.cat(cap, dim=0) if cap is not None else None)

    @torch.no_grad()
    def rollout_latents(
        self, obs: torch.Tensor, ctx_action: torch.Tensor, deltas: torch.Tensor
    ) -> torch.Tensor:
        """`rollout_cost` without the cost: the last predicted frame's latent
        per candidate, `[B, N, N_tok, D]` float32 on `device`. Same call
        shape / noise as `rollout_cost` for the same inputs."""
        B, N = deltas.shape[:2]
        self._check_chunk(B * N)
        action = self.build_action_tensor(ctx_action, deltas)
        z_ctx = self.encode_context(obs)
        N_tok, D = z_ctx.shape[-2:]
        z_ctx_exp = (
            z_ctx.unsqueeze(1).expand(-1, N, -1, -1, -1).reshape(B * N, self.n_context_blocks, N_tok, D)
        )
        outs = [z for _, _, z in self._iter_chunks(z_ctx_exp, action, B * N)]
        return torch.cat(outs, dim=0).view(B, N, N_tok, D)

    def _check_chunk(self, rows: int) -> None:
        """CRN draws one noise per `sample()` call and population costs
        (`rank_mix`) rank the rows of one call, so both silently change
        meaning when a rollout is split into chunks. Refuse
        instead of scoring a different protocol."""
        if rows > self.chunk and (self.crn or self.cost_name in POPULATION_COSTS):
            raise ValueError(
                f"{rows} rows > chunk={self.chunk} with crn={self.crn} / cost={self.cost_name!r}: "
                "CRN and population costs need every row of a call in ONE chunk — raise --chunk"
            )

    def _iter_chunks(self, z_ctx_exp: torch.Tensor, action: torch.Tensor, total: int):
        """Yield `(start, end, z_pred_last [end-start, N_tok, D] float32)` per
        chunk of rows — one `model.sample` call each."""
        T = self.model.num_frames
        N_tok, D = z_ctx_exp.shape[-2:]
        for start in range(0, total, self.chunk):
            end = min(start + self.chunk, total)
            # Frames [n_context_blocks, T) are never read as conditioning in
            # world_model mode (they denoise from noise) — zeros are a valid
            # shape-only fill, matching the sample() docstring's convention.
            z_clean = torch.zeros(
                end - start, T, N_tok, D, device=self.device, dtype=z_ctx_exp.dtype
            )
            z_clean[:, : self.n_context_blocks] = z_ctx_exp[start:end]
            noise = None
            if self.crn:
                # One draw, expanded over the rows of this call.
                noise = torch.randn(
                    1, T, N_tok, D, device=self.device, dtype=z_clean.dtype
                ).expand(end - start, -1, -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                if self.rollout == "ar":
                    out = self.model.sample(
                        None,
                        action[start:end],
                        mode="world_model",
                        num_steps=self.num_steps,
                        n_context_blocks=self.n_context_blocks,
                        num_blocks=self.horizon,
                        z_clean=z_clean,
                        tau_grid=self.tau_grid,
                        guidance_scale=self.guidance_scale,
                        guidance_mode=self.guidance_mode,
                        noise=noise,
                    )
                else:  # "jump" — one skip-head integration H -> H+horizon-1 (== T-1)
                    out = self.model.sample(
                        None,
                        action[start:end],
                        mode="world_model",
                        num_steps=self.num_steps,
                        n_context_blocks=self.n_context_blocks,
                        jump_k=self.horizon - 1,
                        z_clean=z_clean,
                        tau_grid=self.tau_grid,
                        guidance_scale=self.guidance_scale,
                        guidance_mode=self.guidance_mode,
                        noise=noise,
                    )
            # Same read for both rollouts: "ar" denoises blocks H..T-1 in
            # sequence and T-1 is the last of them; "jump" writes T-1
            # directly (n_context_blocks + horizon - 1 == T-1) and leaves
            # every other predicted frame at its initial-noise fill
            # — never read here either way.
            yield start, end, out["z_pred"][:, T - 1].float()

    def close(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
