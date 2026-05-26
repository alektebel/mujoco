"""
MuJoCo humanoid walking — terminal ASCII viewer.

Two simulation modes:

  --mode planar   (default) planar biped: stable, looks like a stick figure
  --mode humanoid           full 3D humanoid: realistic but falls — auto-resets

Controls while running:
  q      quit
  +      speed up simulation
  -      slow down simulation
  r      reset

Run from the repo root:
  python3 sample/humanoid_walk_terminal.py
  python3 sample/humanoid_walk_terminal.py --mode humanoid
"""

import argparse
import curses
import math
import os
import time

import mujoco
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
_REPO_ROOT    = os.path.join(os.path.dirname(__file__), "..")
_PLANAR_XML   = os.path.join(_REPO_ROOT, "sample", "assets", "planar_biped.xml")
_HUMANOID_XML = os.path.join(_REPO_ROOT, "model", "humanoid", "humanoid.xml")

# ── planar biped actuator indices ──────────────────────────────────────────────
_P_HIP_R   = 0
_P_KNEE_R  = 1
_P_ANK_R   = 2
_P_HIP_L   = 3
_P_KNEE_L  = 4
_P_ANK_L   = 5
_P_SH_R    = 6
_P_SH_L    = 7
_P_PITCH   = 8

# ── humanoid actuator indices ──────────────────────────────────────────────────
_H_ABD_Y   = 1
_H_ABD_X   = 2
_H_HIP_X_R = 3
_H_HIP_Y_R = 5
_H_KNEE_R  = 6
_H_ANK_Y_R = 7
_H_ANK_X_R = 8
_H_HIP_X_L = 9
_H_HIP_Y_L = 11
_H_KNEE_L  = 12
_H_ANK_Y_L = 13
_H_ANK_X_L = 14
_H_SH_R    = 15
_H_SH_L    = 18


# ── controllers ───────────────────────────────────────────────────────────────

def _planar_cpg(model, data, phase):
    """CPG gait for the planar biped."""
    amp = 0.45
    data.ctrl[:] = 0.0

    # posture
    pitch      = data.qpos[2]
    pitch_rate = data.qvel[2]
    data.ctrl[_P_PITCH] = np.clip(-8.0 * pitch - 3.0 * pitch_rate, -1.0, 1.0)

    # hip swing
    data.ctrl[_P_HIP_R] = -amp * math.sin(phase)
    data.ctrl[_P_HIP_L] =  amp * math.sin(phase)

    # knee flex only during swing
    data.ctrl[_P_KNEE_R] = 0.4 * max(0.0, math.sin(phase - 0.8))
    data.ctrl[_P_KNEE_L] = 0.4 * max(0.0, math.sin(phase - 0.8 + math.pi))

    # ankle push-off
    data.ctrl[_P_ANK_R] =  0.3 * math.sin(phase)
    data.ctrl[_P_ANK_L] = -0.3 * math.sin(phase)

    # arm counter-swing
    data.ctrl[_P_SH_R] =  0.3 * math.sin(phase)
    data.ctrl[_P_SH_L] = -0.3 * math.sin(phase)


def _humanoid_cpg(model, data, phase):
    """CPG + balance controller for the 3-D humanoid."""
    qw, qx, qy, qz = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
    sinp  = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    roll  = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pr    = data.qvel[4]
    rr    = data.qvel[3]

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


# ── scene layout ──────────────────────────────────────────────────────────────
# body index → ASCII character for each model mode
_PLANAR_GLYPHS = {
    1:  ("O", curses.A_BOLD),   # torso
    2:  ("R", 0),               # thigh_r
    3:  ("r", 0),               # shin_r
    4:  ("J", 0),               # foot_r
    5:  ("L", 0),               # thigh_l
    6:  ("l", 0),               # shin_l
    7:  ("J", 0),               # foot_l
    8:  ("\\", 0),              # uarm_r
    9:  ("\\", 0),              # larm_r
    10: ("/", 0),               # uarm_l
    11: ("/", 0),               # larm_l
}
_HUMANOID_GLYPHS = {
    2:  ("@", curses.A_BOLD),   # head
    1:  ("O", curses.A_BOLD),   # torso
    3:  ("o", 0),               # waist
    4:  ("o", 0),               # pelvis
    5:  ("R", 0), 6: ("r", 0), 7:  ("_", 0),   # right leg
    8:  ("L", 0), 9: ("l", 0), 10: ("_", 0),   # left leg
    11: ("\\", 0), 12: ("\\", 0),              # arms-r
    14: ("/",  0), 15: ("/",  0),              # arms-l
}

_SCALE_Z  = 9.0   # world-z → rows
_SCALE_X  = 5.0   # world-x → cols
_Z_OFFSET = 3     # rows above bottom for ground level


def _w2c(xpos, canvas_rows, canvas_cols, cam_x):
    col = int((xpos[0] - cam_x) * _SCALE_X) % canvas_cols
    row = canvas_rows - _Z_OFFSET - int(xpos[2] * _SCALE_Z)
    return row, col


def _draw(win, model, data, cam_x, speed, sim_time, mode, resets, glyph_map):
    win.erase()
    rows, cols = win.getmaxyx()
    panel_w  = 30
    cv_cols  = max(cols - panel_w, 20)
    cv_rows  = rows - 2

    # ground
    ground_r = cv_rows - _Z_OFFSET + 1
    if 0 <= ground_r < rows - 1:
        try:
            win.addstr(ground_r, 0, "─" * cv_cols)
        except curses.error:
            pass

    # bodies
    for body_id, (ch, attr) in glyph_map.items():
        if body_id >= model.nbody:
            continue
        r, c = _w2c(data.xpos[body_id], cv_rows, cv_cols, cam_x)
        if 0 <= r < rows - 1 and 0 <= c < cv_cols:
            try:
                win.addstr(r, c, ch, attr)
            except curses.error:
                pass

    # ── right panel ──────────────────────────────────────────────
    px = cv_cols + 1
    torso = data.xpos[1]
    vx    = data.qvel[0] if mode == "planar" else data.qvel[0]
    lines = [
        "─── MuJoCo Walker ──────",
        f" mode  : {mode}",
        f" t     : {sim_time:8.2f} s",
        f" x     : {torso[0]:+8.3f} m",
        f" z     : {torso[2]:+8.3f} m",
        f" vx    : {vx:+8.3f} m/s",
        f" speed : {speed:.1f}x",
        f" resets: {resets}",
        "",
        "─── joints (ctrl) ──────",
    ]
    if mode == "planar":
        jnames = ["hip_r", "knee_r", "ank_r", "hip_l", "knee_l", "ank_l", "sh_r", "sh_l"]
        jidx   = [_P_HIP_R, _P_KNEE_R, _P_ANK_R, _P_HIP_L, _P_KNEE_L, _P_ANK_L, _P_SH_R, _P_SH_L]
    else:
        jnames = ["abd_y", "hip_y_R", "knee_R", "ank_R", "hip_y_L", "knee_L", "ank_L"]
        jidx   = [_H_ABD_Y, _H_HIP_Y_R, _H_KNEE_R, _H_ANK_Y_R, _H_HIP_Y_L, _H_KNEE_L, _H_ANK_Y_L]
    for name, idx in zip(jnames, jidx):
        bar_len = int(abs(data.ctrl[idx]) * 8)
        bar_ch  = "█" if data.ctrl[idx] >= 0 else "░"
        lines.append(f" {name:<8}{data.ctrl[idx]:+.2f} {bar_ch * bar_len}")

    lines += [
        "",
        "─── keys ───────────────",
        "  q   quit",
        "  +   faster",
        "  -   slower",
        "  r   reset",
    ]
    for i, ln in enumerate(lines):
        if i >= rows - 1:
            break
        try:
            win.addstr(i, px, ln[: panel_w - 1])
        except curses.error:
            pass

    # header
    title = " MuJoCo Humanoid Walk — side view (X-Z) "
    try:
        win.addstr(0, 0, title, curses.A_REVERSE)
    except curses.error:
        pass

    win.refresh()


# ── reset helpers ─────────────────────────────────────────────────────────────

def _reset_planar(model, data):
    mujoco.mj_resetData(model, data)
    # let it drop to the ground
    for _ in range(200):
        mujoco.mj_step(model, data)


def _reset_humanoid(model, data):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.282
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)


# ── main curses loop ──────────────────────────────────────────────────────────

def run(stdscr, mode):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(0)

    if mode == "planar":
        model = mujoco.MjModel.from_xml_path(_PLANAR_XML)
        data  = mujoco.MjData(model)
        cpg   = _planar_cpg
        glyphs = _PLANAR_GLYPHS
        fall_threshold = 0.25   # torso z below this → reset
        reset_fn = _reset_planar
    else:
        model = mujoco.MjModel.from_xml_path(_HUMANOID_XML)
        data  = mujoco.MjData(model)
        cpg   = _humanoid_cpg
        glyphs = _HUMANOID_GLYPHS
        fall_threshold = 0.45
        reset_fn = _reset_humanoid

    reset_fn(model, data)

    gait_freq  = 1.2
    speed      = 1.0
    phase      = 0.0
    sim_time   = 0.0
    cam_x      = data.xpos[1, 0] - 3.0
    resets     = 0
    wall_prev  = time.time()

    while True:
        key = stdscr.getch()
        if key == ord("q"):
            break
        elif key == ord("+"):
            speed = min(speed * 1.5, 8.0)
        elif key == ord("-"):
            speed = max(speed / 1.5, 0.125)
        elif key == ord("r"):
            reset_fn(model, data)
            phase = sim_time = 0.0
            cam_x = data.xpos[1, 0] - 3.0
            resets += 1

        # ── simulate ─────────────────────────────────────────────
        wall_now = time.time()
        wall_dt  = wall_now - wall_prev
        wall_prev = wall_now

        steps = max(1, int(wall_dt * speed / model.opt.timestep + 0.5))
        steps = min(steps, 200)   # cap to avoid spiral-of-death
        for _ in range(steps):
            phase += 2.0 * math.pi * gait_freq * model.opt.timestep
            cpg(model, data, phase)
            mujoco.mj_step(model, data)
        sim_time += steps * model.opt.timestep

        # auto-reset on fall
        if data.xpos[1, 2] < fall_threshold:
            reset_fn(model, data)
            phase = sim_time = 0.0
            cam_x = data.xpos[1, 0] - 3.0
            resets += 1

        # smooth camera follow
        cam_x += (data.xpos[1, 0] - cam_x - 4.0) * 0.08

        # ── render ───────────────────────────────────────────────
        _draw(stdscr, model, data, cam_x, speed, sim_time, mode, resets, glyphs)

        time.sleep(max(0.0, 1.0 / 30.0 - (time.time() - wall_now)))


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["planar", "humanoid"], default="planar",
                        help="planar: stable 2D biped  |  humanoid: full 3D (auto-resets on fall)")
    args = parser.parse_args()

    for path in (_PLANAR_XML, _HUMANOID_XML):
        if not os.path.isfile(path):
            print(f"ERROR: model not found: {path}")
            print("Run this script from the repository root:")
            print("  python3 sample/humanoid_walk_terminal.py")
            raise SystemExit(1)

    curses.wrapper(run, args.mode)


if __name__ == "__main__":
    main()
