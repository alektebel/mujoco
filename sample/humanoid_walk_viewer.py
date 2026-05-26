"""
MuJoCo humanoid walking — OpenGL viewer (opens a render window).

Requires a display (X11 / Wayland / macOS / Windows).
For a display-free terminal version run humanoid_walk_terminal.py instead.

Two simulation modes:

  --mode planar   (default) stable planar biped
  --mode humanoid           full 3D humanoid (auto-resets on fall)

Run from the repo root:
  python3 sample/humanoid_walk_viewer.py
  python3 sample/humanoid_walk_viewer.py --mode humanoid
"""

import argparse
import math
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

_REPO_ROOT    = os.path.join(os.path.dirname(__file__), "..")
_PLANAR_XML   = os.path.join(_REPO_ROOT, "sample", "assets", "planar_biped.xml")
_HUMANOID_XML = os.path.join(_REPO_ROOT, "model", "humanoid", "humanoid.xml")

# ── actuator indices (planar biped) ───────────────────────────────────────────
_P_HIP_R = 0; _P_KNEE_R = 1; _P_ANK_R = 2
_P_HIP_L = 3; _P_KNEE_L = 4; _P_ANK_L = 5
_P_SH_R  = 6; _P_SH_L   = 7; _P_PITCH = 8

# ── actuator indices (3D humanoid) ────────────────────────────────────────────
_H_ABD_Y = 1; _H_ABD_X = 2; _H_HIP_X_R = 3; _H_HIP_Y_R = 5
_H_KNEE_R = 6; _H_ANK_Y_R = 7; _H_ANK_X_R = 8
_H_HIP_X_L = 9; _H_HIP_Y_L = 11; _H_KNEE_L = 12
_H_ANK_Y_L = 13; _H_ANK_X_L = 14; _H_SH_R = 15; _H_SH_L = 18


def _planar_cpg(data, phase):
    amp = 0.45
    data.ctrl[:] = 0.0
    pitch      = data.qpos[2]
    pitch_rate = data.qvel[2]
    data.ctrl[_P_PITCH] = np.clip(-8.0 * pitch - 3.0 * pitch_rate, -1.0, 1.0)
    data.ctrl[_P_HIP_R] = -amp * math.sin(phase)
    data.ctrl[_P_HIP_L] =  amp * math.sin(phase)
    data.ctrl[_P_KNEE_R] = 0.4 * max(0.0, math.sin(phase - 0.8))
    data.ctrl[_P_KNEE_L] = 0.4 * max(0.0, math.sin(phase - 0.8 + math.pi))
    data.ctrl[_P_ANK_R]  =  0.3 * math.sin(phase)
    data.ctrl[_P_ANK_L]  = -0.3 * math.sin(phase)
    data.ctrl[_P_SH_R]   =  0.3 * math.sin(phase)
    data.ctrl[_P_SH_L]   = -0.3 * math.sin(phase)


def _humanoid_cpg(data, phase):
    qw, qx, qy, qz = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
    sinp  = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    roll  = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pr, rr = data.qvel[4], data.qvel[3]
    data.ctrl[:] = 0.0
    data.ctrl[_H_ABD_Y]   = np.clip(-6.0 * pitch - 2.5 * pr, -1.0, 1.0)
    data.ctrl[_H_ABD_X]   = np.clip(-4.0 * roll  - 1.5 * rr, -1.0, 1.0)
    ank_y = np.clip(-6.0 * pitch - 2.5 * pr, -1.0, 1.0)
    data.ctrl[_H_ANK_Y_R] = ank_y
    data.ctrl[_H_ANK_Y_L] = ank_y
    data.ctrl[_H_ANK_X_R] = np.clip( 4.0 * roll + 1.5 * rr, -1.0, 1.0)
    data.ctrl[_H_ANK_X_L] = np.clip(-4.0 * roll - 1.5 * rr, -1.0, 1.0)
    data.ctrl[_H_HIP_X_R] = np.clip(-5.0 * roll - 1.0 * rr, -1.0, 1.0)
    data.ctrl[_H_HIP_X_L] = np.clip( 5.0 * roll + 1.0 * rr, -1.0, 1.0)
    amp = 0.30
    data.ctrl[_H_HIP_Y_R] =  amp * math.sin(phase)
    data.ctrl[_H_HIP_Y_L] = -amp * math.sin(phase)
    data.ctrl[_H_KNEE_R]  = 0.25 * max(0.0, math.sin(phase + 0.8))
    data.ctrl[_H_KNEE_L]  = 0.25 * max(0.0, math.sin(phase + 0.8 + math.pi))
    data.ctrl[_H_SH_R]    = -0.25 * math.sin(phase)
    data.ctrl[_H_SH_L]    =  0.25 * math.sin(phase)


def _reset_planar(model, data):
    mujoco.mj_resetData(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)


def _reset_humanoid(model, data):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.282
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["planar", "humanoid"], default="planar",
                        help="planar: stable 2D biped  |  humanoid: full 3D (auto-resets on fall)")
    args = parser.parse_args()

    xml_path = _PLANAR_XML if args.mode == "planar" else _HUMANOID_XML
    if not os.path.isfile(xml_path):
        print(f"ERROR: model not found: {xml_path}")
        print("Run from the repo root:  python3 sample/humanoid_walk_viewer.py")
        raise SystemExit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data  = mujoco.MjData(model)

    fall_threshold = 0.25 if args.mode == "planar" else 0.45
    reset_fn = _reset_planar if args.mode == "planar" else _reset_humanoid
    cpg      = _planar_cpg   if args.mode == "planar" else _humanoid_cpg
    gait_freq = 1.2
    phase     = 0.0
    resets    = 0

    reset_fn(model, data)

    with mujoco.viewer.launch_passive(model, data) as v:
        print(f"MuJoCo viewer open (mode={args.mode}) — close the window to quit.")
        wall_prev = time.time()
        while v.is_running():
            wall_now = time.time()
            elapsed  = wall_now - wall_prev
            wall_prev = wall_now

            steps = max(1, int(elapsed / model.opt.timestep + 0.5))
            steps = min(steps, 200)
            for _ in range(steps):
                phase += 2.0 * math.pi * gait_freq * model.opt.timestep
                cpg(data, phase)
                mujoco.mj_step(model, data)

            if data.xpos[1, 2] < fall_threshold:
                reset_fn(model, data)
                phase = 0.0
                resets += 1
                print(f"Reset #{resets} — humanoid fell.")

            v.sync()


if __name__ == "__main__":
    main()
