# Runs inside the RoboLab venv. Launch from the RoboLab checkout, e.g.:
#   cd $ROBOLAB_DIR && OMNI_KIT_ACCEPT_EULA=Y .venv/bin/python <DPC repo>/eval/robolab/run_u80.py \
#       --task BananaInBowlTask --num-envs 4 --headless --remote-port 5560
# with scripts/serve_u80_goals.py (--source droid, planner model / random / oracle) running on that port.
"""Evaluate a DPC u80 chunk-goal plan server on RoboLab tasks (client: eval/robolab/u80_client.py).

RoboLab's own runner (``robolab.eval.runner.run_evaluation``) does reset, success, ``episode_results.jsonl`` and the
videos; this file only registers the DROID joint-position envs with the three cameras the u80 DROID roles need
(``WRIST_LEFT_RIGHT``: primary = over_shoulder_right = DROID exterior_2_left, aux = over_shoulder_left = exterior_1_left,
wrist) and plugs in the client. ``--episode-key`` names the oracle rows to replay (oracle planner; the sim-demo replay:
``--task RubiksCubeAndBananaTask --episode-key simdemo_RubiksCubeAndBanana_ --num-envs 1``).

RoboLab 0.1.1 passes the instruction as a str, v0.3.2 as a dict of fields; the client sends its 'default' text
(``instruction_text``) in both cases.
"""

import argparse
import os
import sys
import traceback

import cv2  # noqa: F401 -- must import before isaaclab. Do not remove

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isaaclab.app import AppLauncher  # noqa: E402

POLICY = "dpc_u80"

parser = argparse.ArgumentParser(description="Evaluate a DPC u80 chunk-goal server.")
parser.add_argument("--remote-host", default="127.0.0.1")
parser.add_argument("--remote-port", type=int, default=5560)
parser.add_argument("--open-loop-horizon", type=int, default=None, help="rows per plan (default: the server's 32)")
parser.add_argument("--episode-key", default="", help="oracle rows key prefix (the client appends env<i>)")
parser.add_argument("--log-dir", default=None, help="per-env per-tick logs (q, q_cmd, goal, FK pose)")
parser.add_argument("--recorded-anchor", default=None, help="diagnostic: oracle npz whose raw/<key>/obs_q anchors each plan")
parser.add_argument("--action-mode", choices=["eef", "joint"], default="eef",
                    help="eef: the flange goals through the per-tick IK (default); joint: the decoded joint "
                         "targets q_anchor + dq straight to the joint-position env (a run with joint slots)")
parser.add_argument("--enable-verbose", action="store_true")
parser.add_argument("--record-image-data", action="store_true")

from robolab.eval.runner import add_common_eval_args, run_evaluation  # noqa: E402

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True

from u80_client import GoalZMQClient  # noqa: E402

_probe = GoalZMQClient(args_cli.remote_host, args_cli.remote_port, timeout_s=10.0)
meta = _probe.call("get_metadata")
_probe.close()
print(f"[run_u80] server: source={meta.get('source')} planner={meta.get('planner')} chunk_len={meta.get('chunk_len')} "
      f"joint_slots={meta.get('joint_slots') or []} action_mode={args_cli.action_mode} "
      f"lang_cfg={(meta.get('planner_args') or {}).get('lang_cfg')}")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa: E402
from robolab.registrations.droid import camera_presets  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402
from u80_client import DPCU80DroidClient  # noqa: E402

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args_cli.enable_subtask
robolab.constants.RECORD_IMAGE_DATA = args_cli.record_image_data
robolab.constants.VERBOSE = args_cli.enable_verbose
auto_register_droid_envs(task_dirs=args_cli.task_dirs, task=args_cli.task, cameras=camera_presets.WRIST_LEFT_RIGHT)


def make_client(args):
    return DPCU80DroidClient(remote_host=args.remote_host, remote_port=args.remote_port,
                              open_loop_horizon=args.open_loop_horizon, episode_key=args.episode_key,
                              log_dir=args.log_dir, recorded_anchor=args.recorded_anchor, action_mode=args.action_mode)


def main():
    run_evaluation(args_cli, policy=POLICY, client_factory=make_client)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[run_u80] terminated with error: {e}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
