#!/usr/bin/env python
"""Write data/specs/robotwin_1020.json: one u80 registry entry per converted RoboTwin task (convert_hdf5_to_lerobot.py).

Both registries ship with the repo, so this is needed only after changing the conversion.

Same entry format as data/specs/mixture_1009.json (``{"spec": OxeSpec fields, "u80": U80Source kwargs, "info"}``),
loaded by data/oxe_specs.py into ``ROBOTWIN_SPECS`` (kept out of the pretrain's MIXTURE_SPECS). Every entry is the
RoboCOIN Cobot Magic shape with the RoboTwin values:

  * spec: root ``aloha-agilex_clean_50/<task>`` under ``data.robotwin_root``, cameras cam_high / cam_left_wrist /
    cam_right_wrist = primary / wrist / aux (OpenWAM's and RoboCOIN's L-canvas order), ``state_keys
    eef_sim_pose_state``, ``extra_columns gripper_open_scale_state``, one stats group for all tasks
    ``robotwin.aloha_agilex.gripper.15`` (the RoboCOIN naming: platform, hand type, fps label);
  * u80: ``bimanual``, ``reader robocoin`` (the pose by name, extrinsic-XYZ rpy), ``grip_action next_state`` (the
    gripper column is the command, stored as state), ``grip_polarity open_high`` (1 = open), ``delta_kind realized``
    (rows = the measured next pose), ``chunk_rule chain`` (registry default: A_k = p_{t+k+1} − p_t, R_k = R_{t+k+1}
    R_tᵀ; for realized rows chain = offset), no hands, no base, ``steps null`` (no subtask labels).

``--variant aloha-agilex_randomized_500`` writes
data/specs/robotwin_r500_1024.json: the same entries for the domain-randomized demos, named ``robotwin_r500.<task>``,
in the SAME stats group (one robot, one action contract: the pooled group stats cover both variants).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
VARIANT = "aloha-agilex_clean_50"
# variant -> (spec-name prefix, registry name); the language caches and the serving CLI use these names
VARIANTS = {"aloha-agilex_clean_50": ("robotwin", "robotwin_1020"),
            "aloha-agilex_randomized_500": ("robotwin_r500", "robotwin_r500_1024")}
GROUP = "robotwin.aloha_agilex.gripper.15"
CAMS = {"primary": "observation.images.cam_high", "wrist": "observation.images.cam_left_wrist",
        "aux": "observation.images.cam_right_wrist"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROBOTWIN_ROOT"), help="converted repos, default $ROBOTWIN_ROOT")
    ap.add_argument("--variant", default=VARIANT, choices=sorted(VARIANTS))
    ap.add_argument("--out", default=None, help="default data/specs/<registry>.json of the variant")
    a = ap.parse_args()
    if not a.root:
        ap.error("set --root or $ROBOTWIN_ROOT")
    prefix, registry = VARIANTS[a.variant]
    a.out = a.out or str(REPO / "data" / "specs" / f"{registry}.json")
    kind = "clean_50" if a.variant == VARIANT else "randomized_500 (domain-randomized)"
    base = Path(a.root) / a.variant
    specs = []
    for d in sorted(p for p in base.iterdir() if (p / "meta" / "info.json").is_file()):
        info = json.loads((d / "meta" / "info.json").read_text())
        task = d.name
        name = f"{prefix}.{task}"
        specs.append({
            "spec": {"name": name, "root": f"{a.variant}/{task}", "primary_cam": CAMS["primary"],
                     "wrist_cam": CAMS["wrist"], "aux_cam": CAMS["aux"], "action_transform": "bimanual",
                     "state_transform": "bimanual", "weight": float(info["total_frames"]), "kind": "lerobot_v3",
                     "action_key": "action", "state_keys": ["eef_sim_pose_state"],
                     "extra_columns": ["gripper_open_scale_state"], "blacklist": None, "source": "robotwin",
                     "stats_group": GROUP,
                     "notes": f"RoboTwin 2.0 aloha-agilex {kind} (HDF5 endpose -> root frame, wxyz read as wxyz); "
                              "scripts/data_prep/robotwin/convert_hdf5_to_lerobot.py"},
            "u80": {"name": name, "kind": "bimanual", "delta_kind": "realized", "cams": CAMS, "reader": "robocoin",
                    "hand_dof": 0, "has_base": False, "grip_action": "next_state", "hand_action": "command",
                    "base_live": [False, False], "base_state_live": False, "base_dead_episodes": [], "steps": None,
                    "grip_polarity": "open_high"},
            "info": {"fps": float(info["fps"]), "episodes": int(info["total_episodes"]),
                     "frames": int(info["total_frames"]), "platform": "aloha-agilex (RoboTwin 2.0 sim)"},
        })
    out = {"header": {"registry": registry, "generator": "scripts/data_prep/robotwin/build_robotwin_specs.py",
                      "variant": a.variant, "group": GROUP,
                      "counts": {"specs": len(specs)},
                      "entry_format": {"spec": "data.oxe_specs.OxeSpec fields", "u80": "data.u80_space.U80Source kwargs"}},
           "specs": specs}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(specs)} specs -> {a.out}")


if __name__ == "__main__":
    main()
