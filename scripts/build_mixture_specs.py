#!/usr/bin/env python3
"""Generate the RoboCOIN / AgiBot spec registry ``data/specs/mixture_1009.json``.

The committed ``data/specs/mixture_1009.json`` is the registry of the released
models, and no user of the release has to run this script. It documents how the
registry was made and is needed only to change it. Its inputs come from
scripts/data_prep/: the RoboCOIN census manifest (``--manifest``) from
robocoin/convert_robocoin.py, and the blacklists, ``base_motion.json`` and
``odometry_alive.json`` (all in ``--b3``) from agibot/griffin_check.py. Fed our
original inputs, it reproduces the committed registry. The converted AgiBot roots
(``--griffin-root``, ``--dex-root``) are read for their ``meta/info.json`` only.
Standard library only; the RoboCOIN v3 repos themselves are not read.

One entry per source dataset, ``{"spec": OxeSpec fields, "u80": U80Source
kwargs, "info": {fps, episodes, frames}}``; ``data/oxe_specs.py`` loads the
first two at import (``MIXTURE_SPECS`` / ``MIXTURE_U80``), ``info`` is
provenance only.

* RoboCOIN (``robocoin.<repo>``): every census repo except ``status != ok`` /
  empty, ``website_excluded`` and repos without ``eef_sim_pose``. Stats
  group ``robocoin.<platform>.<ee>.<fps>`` from the census ``group`` (the Leju
  regroup to dex6+6 stands; ``group_declared`` goes into the notes), with
  ``<ee>`` = ``gripper`` | ``dex<h>`` (h = joints per hand). Gripper / hand
  action = the recorded command unless the census ``semantics.gripper`` /
  ``semantics.hand`` verdict is ``state_t`` → the next state. Steps =
  ``subtask`` where the repo has ``subtask_annotation`` with a vocabulary.
* AgiBot griffin (``agibot.task_<id>``, group ``agibot.gripper``) and AgiBot
  dex (``agibot_dex.task_<id>``, group ``agibot_dex.dex6``): base command live
  per dim from ``base_motion.json`` ``moves_dims``, base state (odometry
  speed / turn rate) live iff ``moves``, dead-odometry episodes from
  ``odometry_alive.json`` (moving tasks only). Griffin specs carry a blacklist
  of bad episodes; dex specs have none.
* Weight = usable frames: the census ``episodes.frames`` (RoboCOIN) or
  ``meta/info.json`` ``total_frames`` (AgiBot; the blacklists list episode
  ids without frame counts, so blacklisted frames are NOT subtracted).
* Dex hands are read by name (``{left,right}_hand_joint_k_rad``): a repo whose
  ``observation.state`` / ``action`` rows are wider than their info.json names
  (35 Unitree dex7 repos: 30 values, 28 names) is dropped
  (``names_width_mismatch``) — which dims the names cover is unverified.
* Pose quarantine (``QUARANTINE``): repos whose raw poses failed a plausibility
  check (arms swapped, another frame, another Euler convention) stay out of the
  registry (header ``quarantined``); deleting an entry re-admits the repo.
* RoboCOIN gripper polarity (``grip_polarity``): ``open_high`` unless
  ``GRIP_POLARITY_OVERRIDES`` names the repo; where the census says
  ``open_low`` the disagreement is written into the spec notes and the header.
* Cameras (``observation.images.`` prefix added): RoboCOIN primary = the census
  ``cameras.openwam.head``, wrist = ``wrist_l``, aux = ``wrist_r``. The census
  fills those fields even where ``openwam_head_found`` is false (39 Galbot G1
  stereo-head repos + 1 Unitree repo, all with both wrists); they are kept and
  the flag goes into the notes. Only a null / unlisted head falls back to the
  first camera key. Griffin: head / hand_left / hand_right; dex: head only.
  ``CAMERA_SWAP`` repos exchange wrist and aux (left / right wrist keys swapped
  in the census); ``CAMERA_MAP`` repos get all three keys from an explicit
  permutation;
  ``USER_DROP`` repos (cameras mixed from one episode to the next) are dropped
  (``camera_mixed``). Per-episode camera drops live in
  ``data/specs/camera_audit_1010.json`` (read by the keep-range pass).

    python3 scripts/build_mixture_specs.py --manifest <robocoin_manifest.json> \\
        --griffin-root <AgiBot griffin tasks> --dex-root <AgiBot dex tasks> --b3 <dir> \\
        --out <registry.json>       # --check: build and print the counts, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "data" / "specs" / "mixture_1009.json"

IMG = "observation.images."
BIMANUAL = "bimanual"                     # == data.oxe_specs.BIMANUAL_TRANSFORM
# Griffin blacklists relative to the loader's stats_dir (<oxe>/_stats), the
# existing ``load_filters`` path.
BLACKLIST_REL = "../agibot_meta/griffin/blacklist"
HAND_DOF = {"gripper": 0, "dex6+6": 6, "dex7+7": 7, "dex12+12": 12}
HAND_JOINT = re.compile(r"^(left|right)_hand_joint_(\d+)_rad$")

# Raw parquet columns per reader (OxeSpec.action_key / state_keys / extra_columns).
ROBOCOIN_GRIPPER_COLS = {"action_key": "action", "state_keys": ["eef_sim_pose_state"],
                         "extra_columns": ["gripper_open_scale_state", "gripper_open_scale_action"]}
ROBOCOIN_DEX_COLS = {"action_key": "action", "state_keys": ["eef_sim_pose_state", "observation.state"],
                     "extra_columns": []}
AGIBOT_COLS = {"action_key": "actions.effector.position",
               "state_keys": ["observation.states.end.position", "observation.states.end.orientation",
                              "observation.states.effector.position"],
               "extra_columns": ["actions.robot.velocity", "observation.states.robot.position",
                                 "observation.states.robot.orientation"]}
AGIBOT_SOURCES = {
    # source: (name prefix, base_motion.json key prefix, stats group, hand_dof, cameras primary / wrist / aux)
    "agibot": ("agibot", "griffin", "agibot.gripper", 0, ("head", "hand_left", "hand_right")),
    "agibot_dex": ("agibot_dex", "dex", "agibot_dex.dex6", 6, ("head", None, None)),
}
DROP_REASONS = ("empty", "status_not_ok", "website_excluded", "no_eef_sim_pose", "unknown_ee_kind",
                "hand_joints_mismatch", "missing_columns", "names_width_mismatch", "camera_mixed")

# Repos whose camera keys hold a different camera from one episode to the next, the primary and the
# wrists included, with no consistent pattern, so no key fix can repair them. Applied after the census
# drop rules (header ``dropped[reason]``).
USER_DROP: dict[str, str] = {
    "AI2_Alphabot_2_insert_straw": "camera_mixed",
    "AI2_Alphabot_2_place_pen": "camera_mixed",
}
# Wrist camera keys exchanged in the census: the registry swaps ``wrist`` (LEFT) and ``aux`` (RIGHT)
# for these repos, found by looking at the pictures. Cameras are not in spec_fingerprint, so no cached
# row changes.
CAMERA_SWAP: frozenset[str] = frozenset({
    "Unitree_G1edu_u3_place_towel", "Unitree_G1edu_u3_place_bread", "Unitree_G1edu_u3_place_bread_1",
    "Agilex_Cobot_Magic_close_drawer_top", "Agilex_Cobot_Magic_storage_object_left",
    "Agilex_Cobot_Magic_pass_object_left_to_right_white_tablecloth",
    "Agilex_Cobot_Magic_pass_object_right_to_left_khaki_tablecloth",
    "Agilex_Cobot_Magic_pass_object_right_to_left_red_tablecloth",
    "Agilex_Cobot_Magic_pass_object_right_to_left_white_tablecloth"})
# Three census camera keys permuted: slot -> the census key that holds that camera, read from which key
# moves when each arm moves and from the head view. The few early episodes recorded with the census
# mapping are dropped (data/specs/camera_audit_1010.json).
CAMERA_MAP: dict[str, dict[str, str]] = {
    "AI2_Alphabot_2_sort_personal_care_items": {"primary": "cam_right_wrist_rgb", "wrist": "cam_front_head_rgb",
                                                "aux": "cam_left_wrist_rgb"},
    "AI2_Alphabot_2_sort_warehouse": {"primary": "cam_right_wrist_rgb", "wrist": "cam_left_wrist_rgb",
                                      "aux": "cam_front_head_rgb"},
}

# Pose quarantine: repos whose raw poses failed the plausibility check. The arm action is computed from
# these poses, so nothing downstream would catch the error. To re-admit a repo, delete its entry and
# regenerate, or first add an explicit, fingerprinted correction to data.u80_space.U80Source.
# c1 .. c7 below are the numbers of the single checks.
QUARANTINE_REASONS = {
    "pose_gate_arm_swap": "c1 = 0.0 in every episode: left y ~ -0.28, right y ~ +0.28 (x / z as the rest of the "
                          "group); left and right are most likely swapped",
    "pose_gate_foreign_frame": "c7: per-repo median xyz ~ (-0.31, 0.47, 0.23) / (-0.23, 0.46, 0.10) against "
                               "(0.49, 0.31, 1.14) for the AI2 group, most with z falling after grasps and x "
                               "moving backward (c3 / c4): an offset plus flipped x / z axes is likely",
    "pose_gate_euler": "c5: the triple fits the (yaw, pitch, roll) reading (int_zyx 0.80) better than the "
                       "adapter's extrinsic XYZ (0.63)",
}
QUARANTINE: dict[str, str] = {
    "Tianqin_A2_box_storage_part": "pose_gate_arm_swap",
    "Tianqin_A2_container_storage_graphics_card": "pose_gate_arm_swap",
    **{f"AI2_Alphabot_2_{t}": "pose_gate_foreign_frame" for t in (
        "brush_egg_wash", "grind_ink", "insert_hose_into_hole", "organize_cosmetics_1", "package_fruit",
        "package_fruit_1", "package_fruit_2", "pour_mung_beans", "shake_test_tube_1", "sort_utensils",
        "stack_blocks", "store_toys_2", "store_toys_3", "store_toys_4", "store_toys_5", "test_electricity",
        "tidy_countertop", "write_text")},
    "Unitree_G1edu_u3_pour_drink": "pose_gate_euler",
}
# RoboCOIN gripper polarity per repo (data.u80_space.U80Source.grip_polarity); every other gripper
# repo is open_high. Empty: the census verdict open_low on 9 Agilex Cobot Magic repos is overridden,
# because the arm is forward of its start at the first closing in every episode and the episodes start
# with a high (= open) value. The disagreements are listed in the header.
GRIP_POLARITY_OVERRIDES: dict[str, str] = {}
# Dex hand joint signs per stats group (data.u80_space.U80Source.hand_sign): + closes the hand on every
# joint, as in the Leju / Airbot groups (joints 0 = open, closing positive). Unitree G1's Dex3 hands are
# mirrored: the left j3-j6 (middle / index) and the right thumb j1 / j2 close in the negative direction.
# j0 (thumb rotation) is not an open / close joint and stays.
HAND_SIGN: dict[str, tuple[int, ...]] = {
    "robocoin.unitree_g1edu_u3.dex7.30": (1, 1, 1, -1, -1, -1, -1,      # left: thumb 0-2, middle 3-4, index 5-6
                                          1, -1, -1, 1, 1, 1, 1),       # right
}
HAND_SIGN_RULE = ("hand_sign per stats group (HAND_SIGN): + closes the hand on every joint; Unitree G1 dex7: left "
                  "fingers j3-j6 and right thumb j1-j2 negated (mirrored Dex3 hands), thumb rotation j0 kept")
GRIP_POLARITY_RULE = ("open_high for every RoboCOIN gripper repo unless GRIP_POLARITY_OVERRIDES names it; the census "
                      "gripper_mode verdict open_low (9 Agilex Cobot Magic repos) is overridden by the pose "
                      "check: c4 forward at the first closing 100 % on all 9, c3 rise:fall >= 0.9 on 7, ambiguous "
                      "on heat_burger (267:453) / heat_sandwich (219:499); episodes start near 0.9 (open) "
                      "in the census first-frame means. Every open_low census side is listed in "
                      "grip_polarity.census_open_low")


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def slug(s: str) -> str:
    """Lowercase, runs of anything but [a-z0-9] → one ``_``, no leading / trailing ``_``."""
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def fps_token(fps: float) -> str:
    f = float(fps)
    return str(int(f)) if f == int(f) else slug(f"{f:g}")


def ee_token(hand_dof: int) -> str:
    return f"dex{hand_dof}" if hand_dof else "gripper"


def robocoin_group(platform: str, hand_dof: int, fps: float) -> str:
    return f"robocoin.{slug(platform)}.{ee_token(hand_dof)}.{fps_token(fps)}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_sha() -> str | None:
    return _git("rev-parse", "HEAD") or None


def generator_dirty() -> bool | None:
    """True when this script differs from (or is not in) HEAD: the registry then comes from the
    commit that adds it, on top of ``git_sha``."""
    out = _git("status", "--porcelain", "--", str(Path(__file__).resolve().relative_to(REPO)))
    return None if out is None else bool(out)


def _cam(key: str | None) -> str | None:
    return IMG + key if key else None


def _u80(name: str, *, cams: dict[str, str | None], reader: str, hand_dof: int, has_base: bool,
         grip_action: str, hand_action: str, base_live: list[bool], base_state_live: bool,
         base_dead_episodes: list[int], steps: str | None, grip_polarity: str = "open_high",
         hand_sign: tuple[int, ...] = ()) -> dict[str, Any]:
    return {"name": name, "kind": BIMANUAL, "delta_kind": "realized", "cams": cams, "reader": reader,
            "hand_dof": int(hand_dof), "has_base": bool(has_base), "grip_action": grip_action,
            "hand_action": hand_action, "base_live": [bool(b) for b in base_live],
            "base_state_live": bool(base_state_live), "base_dead_episodes": sorted(int(e) for e in base_dead_episodes),
            "steps": steps, "grip_polarity": grip_polarity, **({"hand_sign": list(hand_sign)} if hand_sign else {})}


def _spec(name: str, root: str, cams: dict[str, str | None], weight: float, cols: dict[str, Any], *,
          source: str, stats_group: str, blacklist: str | None, notes: str) -> dict[str, Any]:
    return {"name": name, "root": root, "primary_cam": cams["primary"], "wrist_cam": cams["wrist"],
            "aux_cam": cams["aux"], "action_transform": BIMANUAL, "state_transform": BIMANUAL,
            "weight": float(weight), "kind": "lerobot_v3", "action_key": cols["action_key"],
            "state_keys": list(cols["state_keys"]), "extra_columns": list(cols["extra_columns"]),
            "blacklist": blacklist, "source": source, "stats_group": stats_group, "notes": notes}


# --------------------------------------------------------------------------- #
# RoboCOIN                                                                    #
# --------------------------------------------------------------------------- #


def _robocoin_drop_reason(r: dict[str, Any]) -> str | None:
    if r.get("status") == "empty" or not (r.get("episodes") or {}).get("frames"):
        return "empty"
    if r.get("status") != "ok":
        return "status_not_ok"
    if r.get("website_excluded"):
        return "website_excluded"
    if not (r.get("classify") or {}).get("has_eef_sim_pose"):
        return "no_eef_sim_pose"
    if r.get("ee_kind") not in HAND_DOF:
        return "unknown_ee_kind"
    h = HAND_DOF[r["ee_kind"]]
    cl = r["classify"]
    if any(int(cl.get(k) or 0) != h for k in ("hand_joints_L", "hand_joints_R", "a_hand_joints_L", "a_hand_joints_R")):
        return "hand_joints_mismatch"
    schema = r.get("schema") or {}
    if h:                                  # the {left,right}_hand_joint_k_rad names the reader locates
        for names in (schema.get("state_names") or [], schema.get("action_names") or []):
            per = Counter(m.group(1) for m in map(HAND_JOINT.match, names) if m)
            if per.get("left", 0) != h or per.get("right", 0) != h:
                return "hand_joints_mismatch"
    ll = schema.get("list_lengths") or {}
    need = {"eef_sim_pose_state": 12, "action": None, "observation.state": None}
    if h == 0:
        need.update(gripper_open_scale_state=2, gripper_open_scale_action=2)
    for col, width in need.items():
        if col not in ll or (width is not None and list(ll[col]) != [width, width]):
            return "missing_columns"
    if h == 0 and not cl.get("has_gripper_open_scale"):
        return "missing_columns"
    if h:                                  # the hand reader indexes these rows by their names
        for col, names in (("observation.state", schema.get("state_names") or []),
                           ("action", schema.get("action_names") or [])):
            if list(ll[col]) != [len(names), len(names)]:
                return "names_width_mismatch"
    return None


def census_open_low(r: dict[str, Any]) -> dict[str, str]:
    """The census gripper sides whose polarity verdict is ``open_low``: {side: "open_low (<source>)"}
    (``gripper_open_scale_state[<side>]`` entries of the census ``gripper`` block)."""
    out = {}
    for k, v in sorted((r.get("gripper") or {}).items()):
        m = re.fullmatch(r"gripper_open_scale_state\[(.+)\]", k)
        if m and (v or {}).get("polarity") == "open_low":
            out[m.group(1)] = f"open_low ({v.get('polarity_source')})"
    return out


def _robocoin_cams(r: dict[str, Any]) -> tuple[dict[str, str | None], str]:
    """(cams, note); keys checked against the census camera list."""
    cams = r.get("cameras") or {}
    keys = list(cams.get("keys") or [])
    ow = cams.get("openwam") or {}
    on_disk = set(cams.get("on_disk") or [IMG + k for k in keys])
    head, wl, wr = ow.get("head"), ow.get("wrist_l"), ow.get("wrist_r")
    note = ""
    if head and head in keys:
        if not ow.get("openwam_head_found"):
            note = "census openwam head not found; census head kept"
    else:
        if not keys:
            raise ValueError(f"{r.get('repo')}: no camera keys in the census")
        head, wl, wr = keys[0], None, None
        note = "no census head; primary = first camera, wrists padded"
    out = {"primary": _cam(head), "wrist": _cam(wl if wl in keys else None), "aux": _cam(wr if wr in keys else None)}
    for k in out.values():
        if k and k not in on_disk:
            raise ValueError(f"{r.get('repo')}: camera {k} is not on disk ({sorted(on_disk)})")
    return out, note


def robocoin_entry(repo: str, r: dict[str, Any]) -> dict[str, Any]:
    h = HAND_DOF[r["ee_kind"]]
    platform, ee, fps_s = str(r["group"]).split("|")
    fps = float(r["fps"])
    if platform != r["platform"] or ee != r["ee_kind"] or float(fps_s) != fps:
        raise ValueError(f"{repo}: census group {r['group']!r} disagrees with platform / ee_kind / fps "
                         f"({r['platform']!r}, {r['ee_kind']!r}, {fps})")
    if Path(str(r.get("root", repo))).name != repo:
        raise ValueError(f"{repo}: census root {r.get('root')!r} is not <robocoin_root>/{repo}")
    sem = r.get("semantics") or {}
    verdict = {k: (sem.get(k) or {}).get("verdict") for k in ("eef", "gripper", "hand")}
    grip_action = "next_state" if verdict["gripper"] == "state_t" else "command"
    hand_action = "next_state" if verdict["hand"] == "state_t" else "command"
    sub = r.get("subtask_annotation") or {}
    steps = "subtask" if sub.get("present") and sub.get("has_vocab_jsonl") else None
    cams, cam_note = _robocoin_cams(r)
    if repo in CAMERA_SWAP and repo in CAMERA_MAP:
        raise ValueError(f"{repo}: in both CAMERA_SWAP and CAMERA_MAP")
    if repo in CAMERA_SWAP:
        cams = {**cams, "wrist": cams["aux"], "aux": cams["wrist"]}
        cam_note = "; ".join(x for x in (cam_note, "wrist / aux keys swapped (CAMERA_SWAP)") if x)
    if repo in CAMERA_MAP:
        remap = {k: _cam(v) for k, v in CAMERA_MAP[repo].items()}
        if set(remap) != {"primary", "wrist", "aux"} or sorted(remap.values()) != sorted(v for v in cams.values() if v):
            raise ValueError(f"{repo}: CAMERA_MAP {CAMERA_MAP[repo]} is not a permutation of the census keys {cams}")
        cams = remap
        cam_note = "; ".join(x for x in (cam_note, "camera keys permuted (CAMERA_MAP)") if x)
    group = robocoin_group(platform, h, fps)
    notes = [f"census eef={verdict['eef']} gripper={verdict['gripper']} hand={verdict['hand']}",
             f"group_declared={r.get('group_declared')}", f"fps={fps_token(fps)}"]
    if cam_note:
        notes.append(cam_note)
    polarity = GRIP_POLARITY_OVERRIDES.get(repo, "open_high") if h == 0 else "open_high"
    census_low = census_open_low(r) if h == 0 else {}
    if polarity != "open_high":
        notes.append(f"grip_polarity={polarity} (GRIP_POLARITY_OVERRIDES)")
    hand_sign = HAND_SIGN.get(group, ()) if h else ()
    if hand_sign:
        if len(hand_sign) != 2 * h:
            raise ValueError(f"HAND_SIGN[{group!r}] has {len(hand_sign)} signs for hand_dof {h}")
        notes.append(f"hand_sign={''.join('+' if x > 0 else '-' for x in hand_sign)} (HAND_SIGN)")
    if census_low:
        notes.append(f"census polarity {census_low} differs from grip_polarity={polarity}"
                     if polarity == "open_high" else f"census polarity {census_low}")
    name = f"robocoin.{repo}"
    eps = r["episodes"]
    return {
        "spec": _spec(name, repo, cams, eps["frames"], ROBOCOIN_DEX_COLS if h else ROBOCOIN_GRIPPER_COLS,
                      source="robocoin", stats_group=group, blacklist=None, notes="; ".join(notes)),
        "u80": _u80(name, cams=cams, reader="robocoin", hand_dof=h, has_base=False, grip_action=grip_action,
                    hand_action=hand_action, base_live=[False, False], base_state_live=False,
                    base_dead_episodes=[], steps=steps, grip_polarity=polarity, hand_sign=hand_sign),
        "info": {"fps": fps, "episodes": int(eps.get("converted", eps.get("on_disk", 0)) or 0),
                 "frames": int(eps["frames"]), "platform": platform, **({"camera_note": cam_note} if cam_note else {}),
                 **({"census_open_low": census_low} if census_low else {})},
    }


def build_robocoin(manifest: dict[str, Any], quarantine: dict[str, str] | None = None,
                   ) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, list[str]]]:
    """``(entries, dropped, quarantined)``: drop rules first (``dropped[reason]``), then the
    pose quarantine (``quarantined[reason]``; ``quarantine`` None = ``QUARANTINE``)."""
    quarantine = QUARANTINE if quarantine is None else quarantine
    bad = sorted({v for v in quarantine.values()} - set(QUARANTINE_REASONS))
    if bad:
        raise ValueError(f"unknown quarantine reason(s) {bad}; known: {sorted(QUARANTINE_REASONS)}")
    entries, dropped = [], {k: [] for k in DROP_REASONS}
    quarantined: dict[str, list[str]] = {k: [] for k in QUARANTINE_REASONS}
    for repo in sorted(manifest["repos"]):
        r = manifest["repos"][repo]
        if r.get("repo", repo) != repo:
            raise ValueError(f"manifest key {repo!r} != repo field {r.get('repo')!r}")
        why = _robocoin_drop_reason(r) or USER_DROP.get(repo)
        if why:
            dropped[why].append(repo)
            continue
        if repo in quarantine:
            quarantined[quarantine[repo]].append(repo)
            continue
        entries.append(robocoin_entry(repo, r))
    return entries, dropped, quarantined


# --------------------------------------------------------------------------- #
# AgiBot (griffin + dex)                                                      #
# --------------------------------------------------------------------------- #


def _task_ids(root: Path) -> list[int]:
    ids = [int(p.name.split("_", 1)[1]) for p in root.iterdir()
           if p.is_dir() and re.fullmatch(r"task_\d+", p.name) and (p / "meta" / "info.json").is_file()]
    return sorted(ids)


def agibot_entry(source: str, root: Path, tid: int, b3: Path, motion: dict[str, Any],
                 odometry: dict[str, Any]) -> dict[str, Any]:
    prefix, b3_key, group, h, (cp, cw, ca) = AGIBOT_SOURCES[source]
    task = f"task_{tid}"
    info = json.loads((root / task / "meta" / "info.json").read_text())
    feats = info.get("features") or {}
    cams = {"primary": _cam(cp), "wrist": _cam(cw), "aux": _cam(ca)}
    for k in [*cams.values(), AGIBOT_COLS["action_key"], *AGIBOT_COLS["state_keys"], *AGIBOT_COLS["extra_columns"]]:
        if k and k not in feats:
            raise ValueError(f"{source}/{task}: feature {k} missing from meta/info.json")
    eff = int((feats["observation.states.effector.position"].get("shape") or [0])[0])
    if eff != (2 * h if h else 2):
        raise ValueError(f"{source}/{task}: effector width {eff} does not fit hand_dof={h}")
    key = f"{b3_key}/{task}"
    if key not in motion:
        raise ValueError(f"{key} missing from {b3 / 'base_motion.json'}")
    m = motion[key]
    moves, dims = bool(m["moves"]), [bool(x) for x in m["moves_dims"]]
    dead = [int(e) for e in (odometry.get(key) or {}).get("dead", [])] if moves else []
    if moves and key not in odometry:
        raise ValueError(f"{key} moves but has no entry in {b3 / 'odometry_alive.json'}")
    blacklist, n_black = None, 0
    if source == "agibot":
        bl = b3 / "blacklist" / f"{task}.json"
        if bl.is_file():
            blacklist = f"{BLACKLIST_REL}/{task}.json"
            n_black = len(json.loads(bl.read_text()).get("episodes", []))
    name = f"{prefix}.{task}"
    fps = float(info["fps"])
    notes = [f"{b3_key} {task}", f"base moves={moves} dims={dims}", f"fps={fps_token(fps)}"]
    if blacklist:
        notes.append(f"blacklist {n_black} eps (frames not subtracted from weight)")
    if dead:
        notes.append(f"dead odometry {len(dead)} eps")
    return {
        "spec": _spec(name, task, cams, info["total_frames"], AGIBOT_COLS, source=source, stats_group=group,
                      blacklist=blacklist, notes="; ".join(notes)),
        "u80": _u80(name, cams=cams, reader="agibot", hand_dof=h, has_base=True, grip_action="command",
                    hand_action="command", base_live=dims, base_state_live=moves, base_dead_episodes=dead,
                    steps="action_config"),
        "info": {"fps": fps, "episodes": int(info["total_episodes"]), "frames": int(info["total_frames"]),
                 "blacklisted_episodes": n_black},
    }


def build_agibot(source: str, root: Path | None, b3: Path) -> list[dict[str, Any]]:
    if root is None:
        return []
    motion = json.loads((b3 / "base_motion.json").read_text())
    odometry = json.loads((b3 / "odometry_alive.json").read_text())
    return [agibot_entry(source, root, t, b3, motion, odometry) for t in _task_ids(root)]


# --------------------------------------------------------------------------- #
# Registry                                                                    #
# --------------------------------------------------------------------------- #


def build_registry(manifest: dict[str, Any], griffin_root: Path | None, dex_root: Path | None, b3: Path, *,
                   inputs: dict[str, Any] | None = None, quarantine: dict[str, str] | None = None) -> dict[str, Any]:
    """The registry dict ``{"header", "specs"}``; ``griffin_root`` / ``dex_root`` None = source skipped;
    ``quarantine`` None = ``QUARANTINE`` (repo → reason)."""
    quarantine = QUARANTINE if quarantine is None else quarantine
    rc, dropped, quarantined = build_robocoin(manifest, quarantine)
    unmatched = sorted(set(quarantine) - {r for v in quarantined.values() for r in v})
    entries = rc + build_agibot("agibot", griffin_root, b3) + build_agibot("agibot_dex", dex_root, b3)
    names = [e["spec"]["name"] for e in entries]
    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup:
        raise ValueError(f"duplicate spec names {dup}")
    # A group id must name one census group (platform, ee, fps) — slug collisions raise.
    census_of: dict[str, set[str]] = defaultdict(set)
    for e in rc:
        census_of[e["spec"]["stats_group"]].add(
            f"{e['info']['platform']}|{e['u80']['hand_dof']}|{e['info']['fps']}")
    clash = {g: sorted(c) for g, c in census_of.items() if len(c) > 1}
    if clash:
        raise ValueError(f"stats group ids collide after slugging: {clash}")
    groups: dict[str, dict[str, Any]] = {}
    for e in entries:
        s, u, i = e["spec"], e["u80"], e["info"]
        g = groups.setdefault(s["stats_group"], {"source": s["source"], "specs": 0, "episodes": 0, "frames": 0,
                                                 "fps": i["fps"], "hand_dof": u["hand_dof"],
                                                 "has_base": u["has_base"]})
        if g["fps"] != i["fps"] or g["hand_dof"] != u["hand_dof"] or g["source"] != s["source"]:
            raise ValueError(f"group {s['stats_group']} mixes fps / hand_dof / source ({s['name']})")
        g["specs"] += 1
        g["episodes"] += i["episodes"]
        g["frames"] += i["frames"]
    for g, gi in groups.items():
        if gi["source"] == "robocoin":
            gi["platform"] = sorted({e["info"]["platform"] for e in rc if e["spec"]["stats_group"] == g})[0]
    singletons = sorted(g for g, gi in groups.items() if gi["specs"] == 1)
    rc_groups = sorted(g for g, gi in groups.items() if gi["source"] == "robocoin")
    cam_notes = Counter(e["info"]["camera_note"] for e in rc if "camera_note" in e["info"])
    open_low = {e["spec"]["root"]: e["info"]["census_open_low"] for e in rc if "census_open_low" in e["info"]}
    header = {
        "registry": "mixture_1009",
        "design": "see the docstring of the generator",
        "generator": "scripts/build_mixture_specs.py",
        "git_sha": git_sha(),
        "generator_dirty": generator_dirty(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "inputs": inputs or {},
        "entry_format": {"spec": "data.oxe_specs.OxeSpec fields (omitted = dataclass default)",
                         "u80": "data.u80_space.U80Source kwargs (kind=bimanual)",
                         "info": "provenance only: fps, episodes, frames"},
        "counts": {"specs": len(entries), "by_source": dict(Counter(e["spec"]["source"] for e in entries)),
                   "by_group": {g: groups[g]["specs"] for g in sorted(groups)},
                   "dropped": {k: len(v) for k, v in dropped.items() if v},
                   "quarantined": {k: len(v) for k, v in quarantined.items() if v}},
        "robocoin_groups": rc_groups,
        "groups": {g: groups[g] for g in sorted(groups)},
        "singleton_groups": singletons,
        "dropped": {k: v for k, v in dropped.items() if v},
        "quarantined": {k: v for k, v in quarantined.items() if v},
        "quarantine_reasons": {k: QUARANTINE_REASONS[k] for k, v in quarantined.items() if v},
        "quarantine_unmatched": unmatched,
        "hand_sign": {g: {"signs": list(v), "specs": sum(1 for e in rc if e["spec"]["stats_group"] == g)}
                      for g, v in sorted(HAND_SIGN.items())},
        "camera_swap": {"repos": sorted(r for r in CAMERA_SWAP if f"robocoin.{r}" in names),
                        "unmatched": sorted(r for r in CAMERA_SWAP if f"robocoin.{r}" not in names)},
        "camera_map": {"repos": {r: CAMERA_MAP[r] for r in sorted(CAMERA_MAP) if f"robocoin.{r}" in names},
                       "unmatched": sorted(r for r in CAMERA_MAP if f"robocoin.{r}" not in names)},
        "grip_polarity": {"overrides": dict(sorted(GRIP_POLARITY_OVERRIDES.items())),
                          "census_open_low": open_low},
        "manifest_not_datasets": list(manifest.get("not_datasets") or []),
        "rules": {
            "weight": {"robocoin": "census episodes.frames (converted episodes)",
                       "agibot": "meta/info.json total_frames; blacklisted episodes NOT subtracted (the "
                                 "blacklist JSONs list episode ids without frame counts)",
                       "agibot_dex": "meta/info.json total_frames (no blacklist)"},
            "grip_action / hand_action": "next_state iff the census semantics.gripper / semantics.hand verdict "
                                         "is state_t, else command; AgiBot always command",
            "steps": "robocoin: subtask iff subtask_annotation.present and has_vocab_jsonl; agibot: action_config",
            "base": "AgiBot only: base_live = base_motion.json moves_dims, base_state_live = moves, "
                    "base_dead_episodes = odometry_alive.json dead (moving tasks only)",
            "cameras": "robocoin: census openwam head / wrist_l / wrist_r whenever head is set (also where "
                       "openwam_head_found is false); null head -> first camera key, wrists padded; griffin: "
                       "head / hand_left / hand_right; dex: head; CAMERA_SWAP repos: wrist / aux exchanged; "
                       "CAMERA_MAP repos: all three keys permuted",
            "camera_notes": dict(cam_notes),
            "camera_mixed": "USER_DROP: repos whose camera keys change camera from one episode to the next",
            "grip_polarity": GRIP_POLARITY_RULE,
            "hand_sign": HAND_SIGN_RULE,
            "names_width_mismatch": "dex repos whose observation.state / action rows are wider than their "
                                    "info.json names are dropped (the hand joints are located by name; which "
                                    "dims the names cover is unverified)",
            "stats_group": "robocoin.<slug(platform)>.<gripper|dex<h>>.<fps>, agibot.gripper, agibot_dex.dex6",
        },
    }
    return {"header": header, "specs": entries}


def dumps_registry(reg: dict[str, Any]) -> str:
    """Indented header, one JSON line per spec entry (reviewable per-spec diffs)."""
    head = json.dumps(reg["header"], indent=1, sort_keys=False)
    head = "\n".join(" " + ln if i else ln for i, ln in enumerate(head.splitlines()))
    lines = [json.dumps(e, separators=(", ", ": ")) for e in reg["specs"]]
    return '{\n "header": ' + head + ',\n "specs": [\n  ' + ",\n  ".join(lines) + "\n ]\n}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True, help="RoboCOIN census manifest (scripts/data_prep/robocoin/convert_robocoin.py)")
    ap.add_argument("--griffin-root", type=Path, required=True, help="AgiBot griffin tasks/ directory")
    ap.add_argument("--dex-root", type=Path, required=True, help="AgiBot dex tasks/ directory")
    ap.add_argument("--b3", type=Path, required=True,
                    help="AgiBot metadata directory: blacklist/task_<id>.json, base_motion.json, odometry_alive.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="build and print the counts, write nothing")
    args = ap.parse_args(argv)
    for p in (args.manifest, args.griffin_root, args.dex_root, args.b3):
        if not p.exists():
            raise SystemExit(f"input {p} does not exist")
    manifest = json.loads(args.manifest.read_text())
    b3_files = {n: sha256_file(args.b3 / n) for n in ("base_motion.json", "odometry_alive.json")}
    inputs = {"manifest": str(args.manifest), "manifest_sha256": sha256_file(args.manifest),
              "manifest_created": manifest.get("created"), "census_version": manifest.get("census_version"),
              "robocoin_v3_root": manifest.get("dst"), "griffin_root": str(args.griffin_root),
              "dex_root": str(args.dex_root), "b3": str(args.b3), "b3_sha256": b3_files}
    reg = build_registry(manifest, args.griffin_root, args.dex_root, args.b3, inputs=inputs)
    h = reg["header"]
    print(json.dumps(h["counts"], indent=1))
    print(f"robocoin groups ({len(h['robocoin_groups'])}): {h['robocoin_groups']}")
    print(f"singleton groups: {h['singleton_groups']}")
    print(f"camera notes: {h['rules']['camera_notes']}")
    print(f"quarantined (pose check): {h['counts']['quarantined']}")
    if h["quarantine_unmatched"]:
        print(f"[warn] QUARANTINE entries matching no kept census repo: {h['quarantine_unmatched']}")
    print(f"camera swap (wrist / aux): {h['camera_swap']['repos']}")
    if h["camera_swap"]["unmatched"]:
        print(f"[warn] CAMERA_SWAP entries matching no registered repo: {h['camera_swap']['unmatched']}")
    print(f"camera map (three keys): {sorted(h['camera_map']['repos'])}")
    if h["camera_map"]["unmatched"]:
        print(f"[warn] CAMERA_MAP entries matching no registered repo: {h['camera_map']['unmatched']}")
    print(f"census open_low gripper repos (grip_polarity kept per GRIP_POLARITY_OVERRIDES): "
          f"{len(h['grip_polarity']['census_open_low'])}")
    if not args.check:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(dumps_registry(reg))
        print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, {h['counts']['specs']} specs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
