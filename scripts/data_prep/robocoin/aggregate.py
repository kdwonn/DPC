"""Platform, camera and end-effector rules for RoboCOIN repos, imported by convert_robocoin.py.

* ``platform_of``: the robot platform of a repo, from its info.json robot_type (the platforms of Table I of the
  RoboCOIN paper, arXiv 2511.17441).
* ``pick_cams``: head and wrist cameras, by OpenWAM's priority lists plus a few RoboCOIN head keys they miss.
* ``classify``: end-effector kind and the pose / gripper / hand columns, from info.json feature names.
Standard library only.
"""
from __future__ import annotations

import re

# raw info.json robot_type (lower-cased, '-'/' ' -> '_') -> paper platform (Table I, arXiv 2511.17441v3)
PLATFORM_RULES = [
    (r"split_aloha|agilex_split", "Agilex Split ALOHA"),
    (r"cobot_magic|agilex_cobot_magic|aloha", "Agilex Cobot Magic"),
    (r"r1_lite|galaxea", "Galaxea R1 Lite"),
    (r"rmc_aida|aida", "Realman RMC-AIDA-L"),
    (r"rs_02|rs02", "Realman Rs-02"),
    (r"rs_01|rs01", "Realman Rs-01"),
    (r"realman", "Realman (unspecified)"),
    (r"agibot|a2d|ruantong", "Tianqing A2D / AgiBot-g1 repos"),
    (r"alpha_?bot_?2|alphabot2", "AI2 AlphaBot 2"),
    (r"alpha_?bot_?1s|alphabot1s", "AI2 AlphaBot 1s"),
    (r"alpha_?bot", "AI2 AlphaBot (unspecified)"),
    (r"galbot", "Galbot G1"),
    (r"tianq", "Tianqing A2D / AgiBot-g1 repos"),
    (r"airbot|mmk2", "Airbot MMK2"),
    (r"kuavo|leju", "Leju Kuavo 4"),
    (r"unitree|g1edu", "Unitree G1edu-u3"),
]


def platform_of(robot_type: str, repo: str) -> str:
    key = re.sub(r"[-\s]+", "_", (robot_type or "").lower())
    for pat, name in PLATFORM_RULES:
        if re.search(pat, key):
            return name
    key = re.sub(r"[-\s]+", "_", repo.split("/")[-1].lower())
    for pat, name in PLATFORM_RULES:
        if re.search(pat, key):
            return name + " [by repo name]"
    return f"UNMAPPED:{robot_type}"


# OpenWAM robocoin.py HEAD_CAMERA_PRIORITY / WRIST_*_CANDIDATES (keys without "observation.images."),
# extended at the end with the RoboCOIN head keys OpenWAM's list misses (HEAD_EXTRA).
HEAD_PRIORITY = ["cam_high_rgb", "cam_head_rgb", "cam_head_right_rgb", "cam_head_left_rgb", "cam_high_right_rgb",
                 "cam_high_left_rgb", "cam_high_realsense_rgb", "cam_front_rgb", "cam_front_head_rgb",
                 "cam_front_chest_rgb", "cam_chest_rgb", "camera_head_rgb", "cam_left_high", "ego_view"]
HEAD_EXTRA = ["cam_left_head_rgb", "cam_right_head_rgb", "cam_front_head", "cam_third_view"]
WRIST_L = ["cam_left_wrist_rgb", "cam_left_wrist_rgb_rgb", "camera_left_wrist_rgb", "cam_left_wrist"]
WRIST_R = ["cam_right_wrist_rgb", "cam_right_wrist_rgb_rgb", "camera_right_wrist_rgb", "cam_right_wrist"]
WRIST_EXTRA_L, WRIST_EXTRA_R = ["color_left_wrist"], ["color_right_wrist"]


def pick_cams(keys):
    keys = [k.replace("observation.images.", "") for k in keys]
    first = lambda cands: next((c for c in cands if c in keys), None)  # noqa: E731
    head_ow = first(HEAD_PRIORITY)
    head = head_ow or first(HEAD_EXTRA)
    wl_ow, wr_ow = first(WRIST_L), first(WRIST_R)
    wl, wr = wl_ow or first(WRIST_EXTRA_L), wr_ow or first(WRIST_EXTRA_R)
    return {"head": head, "wrist_l": wl, "wrist_r": wr, "openwam_head_found": head_ow is not None,
            "openwam_wrists_found": (wl_ow is not None) + (wr_ow is not None)}


def names_of(feat: dict | None) -> list[str]:
    if not feat:
        return []
    n = feat.get("names") or []
    return [str(x) for x in n] if isinstance(n, list) else []


def classify(info: dict) -> dict:
    f = info.get("features", {})
    st, ac = names_of(f.get("observation.state")), names_of(f.get("action"))
    has_grip_cols = "gripper_open_scale_state" in f and "gripper_open_scale_action" in f
    has_sim = "eef_sim_pose_state" in f and "eef_sim_pose_action" in f

    def count(names, pat):
        return sum(1 for x in names if re.search(pat, x))

    out = {
        "state_dim": (f.get("observation.state") or {}).get("shape", [None])[0],
        "action_dim": (f.get("action") or {}).get("shape", [None])[0],
        "state_has_names": bool(st), "action_has_names": bool(ac),
        "arm_joints_L": count(st, r"^left_arm_joint"), "arm_joints_R": count(st, r"^right_arm_joint"),
        "hand_joints_L": count(st, r"^left_hand_joint"), "hand_joints_R": count(st, r"^right_hand_joint"),
        "a_hand_joints_L": count(ac, r"^left_hand_joint"), "a_hand_joints_R": count(ac, r"^right_hand_joint"),
        "gripper_in_state": count(st, r"gripper"),
        "eef_in_state": count(st, r"eef_(pos|rot)"),
        "eef_in_action": count(ac, r"eef_(pos|rot)"),
        "other_state": sorted({re.sub(r"_?\d+(_rad|_m)?$", "", x) for x in st
                               if not re.search(r"^(left|right)_(arm_joint|hand_joint|eef_|gripper)", x)}),
        "has_gripper_open_scale": has_grip_cols, "has_eef_sim_pose": has_sim,
        "annotation_features": sorted(k for k in f if re.search(r"annotation|_direction_|_velocity_|_acc_mag_|gripper_mode|gripper_activity", k)),
    }
    kL, kR = out["hand_joints_L"], out["hand_joints_R"]
    akL, akR = out["a_hand_joints_L"], out["a_hand_joints_R"]
    if not has_sim:
        out["ee_kind"] = "no_eef_sim_pose"
    elif has_grip_cols:
        out["ee_kind"] = "gripper"
    elif has_sim and 0 < akL <= 24 and 0 < akR <= 24 and akL == kL and akR == kR:
        out["ee_kind"] = f"dex{kL}+{kR}"
    else:
        out["ee_kind"] = "pose_only(no grip cols, finger gate fails)"
    return out
