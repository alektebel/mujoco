#!/usr/bin/env python3
"""
ur5_termux.py  —  UR5 arm in half-block truecolor in your terminal.

TERMUX SETUP (once):
  pkg update && pkg install python mesa
  pip install mujoco numpy

USAGE:
  python3 ur5_termux.py               # auto-size, 20 FPS
  python3 ur5_termux.py --fps 12      # easier on older phones
  python3 ur5_termux.py --cols 50     # portrait mode
  python3 ur5_termux.py --cam side    # side view
"""
import os, sys

if "MUJOCO_GL" not in os.environ:
    _on_android = os.path.isdir("/data/data/com.termux") or "ANDROID_ROOT" in os.environ
    os.environ["MUJOCO_GL"] = "egl" if _on_android else "osmesa"

import argparse, math, shutil, signal, time
import numpy as np

try:
    import mujoco
except ModuleNotFoundError:
    print("mujoco not found.\n  pkg install python mesa && pip install mujoco numpy")
    sys.exit(1)

_UR5_XML = """
<mujoco model="ur5">
  <option gravity="0 0 -9.81" timestep="0.002"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
    <rgba haze="0.1 0.15 0.2 1"/>
    <global azimuth="140" elevation="-18" fovy="45"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient"
             rgb1="0.18 0.22 0.28" rgb2="0.05 0.06 0.08" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.12 0.14 0.16" rgb2="0.08 0.09 0.10" width="512" height="512" mark="none"/>
    <material name="floor_mat"    texture="grid" texrepeat="4 4" texuniform="true" reflectance="0.1"/>
    <material name="link_blue"    rgba="0.18 0.42 0.72 1"/>
    <material name="link_dark"    rgba="0.15 0.16 0.18 1"/>
    <material name="joint_silver" rgba="0.65 0.67 0.68 1"/>
    <material name="ee_red"       rgba="0.82 0.12 0.12 1"/>
  </asset>
  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" material="floor_mat" condim="3"/>
    <light name="main" pos="1.2 -0.8 2.0" dir="-0.5 0.4 -1"
           diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3" castshadow="true"/>
    <light name="fill" pos="-1.0 1.0 1.5" dir="0.4 -0.4 -1"
           diffuse="0.3 0.35 0.4" specular="0 0 0" castshadow="false"/>
    <light name="rim"  pos="0 0.5 0.2"   dir="0 -0.5 0.8"
           diffuse="0.15 0.2 0.25" specular="0 0 0" castshadow="false"/>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.10 0.025" pos="0 0 0.025" material="link_dark"/>
      <geom type="cylinder" size="0.075 0.04" pos="0 0 0.089"  material="link_dark"/>
      <body name="shoulder" pos="0 0 0.089159">
        <joint name="shoulder_pan"  type="hinge" axis="0 0 1" range="-6.28 6.28" damping="2"/>
        <geom  type="cylinder" size="0.062 0.035" material="joint_silver"/>
        <body name="upper_arm" pos="0 0.135 0">
          <joint name="shoulder_lift" type="hinge" axis="0 1 0" range="-6.28 6.28" damping="2"/>
          <geom  type="cylinder" size="0.056 0.03" material="joint_silver"/>
          <geom  type="capsule"  fromto="0 0 0 0 -0.135 0.425" size="0.038" material="link_blue"/>
          <geom  type="cylinder" size="0.048 0.028" pos="0 -0.135 0.425" material="link_dark"/>
          <body name="forearm" pos="0 -0.135 0.425">
            <joint name="elbow" type="hinge" axis="0 1 0" range="-6.28 6.28" damping="1.5"/>
            <geom  type="cylinder" size="0.044 0.025" material="joint_silver"/>
            <geom  type="capsule"  fromto="0 0 0 0 0.135 0.39225" size="0.030" material="link_blue"/>
            <geom  type="cylinder" size="0.038 0.022" pos="0 0.135 0.39225" material="link_dark"/>
            <body name="wrist1" pos="0 0.135 0.39225">
              <joint name="wrist_1" type="hinge" axis="0 1 0" range="-6.28 6.28" damping="0.8"/>
              <geom  type="cylinder" size="0.034 0.020" material="joint_silver"/>
              <geom  type="capsule"  fromto="0 0 0 0 0.09315 0" size="0.026" material="link_dark"/>
              <body name="wrist2" pos="0 0.09315 0">
                <joint name="wrist_2" type="hinge" axis="0 0 1" range="-6.28 6.28" damping="0.8"/>
                <geom  type="cylinder" size="0.032 0.018" euler="90 0 0" material="joint_silver"/>
                <geom  type="capsule"  fromto="0 0 0 0 0 0.09465" size="0.026" material="link_dark"/>
                <body name="wrist3" pos="0 0 0.09465">
                  <joint name="wrist_3" type="hinge" axis="0 1 0" range="-6.28 6.28" damping="0.5"/>
                  <geom  type="cylinder" size="0.030 0.015" material="joint_silver"/>
                  <body name="ee_link" pos="0 0.0823 0">
                    <geom type="cylinder" size="0.028 0.008" euler="90 0 0" material="link_dark"/>
                    <geom type="box" size="0.010 0.030 0.005" pos=" 0.018 0 0.035" material="ee_red"/>
                    <geom type="box" size="0.010 0.030 0.005" pos="-0.018 0 0.035" material="ee_red"/>
                    <geom type="sphere" size="0.006" pos="0 0 0.065" rgba="1.0 0.8 0.0 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_CAMERAS = {
    "default": dict(azimuth=140, elevation=-22, distance=1.8, lookat=[0.0, 0.05, 0.55]),
    "front":   dict(azimuth=0,   elevation=-22, distance=1.8, lookat=[0.0, 0.05, 0.55]),
    "side":    dict(azimuth=90,  elevation=-18, distance=1.8, lookat=[0.0, 0.05, 0.55]),
    "top":     dict(azimuth=140, elevation=-70, distance=1.6, lookat=[0.0, 0.00, 0.60]),
}

def _resize(frame, h, w):
    src_h, src_w = frame.shape[:2]
    ri = np.round(np.linspace(0, src_h-1, h)).astype(int)
    ci = np.round(np.linspace(0, src_w-1, w)).astype(int)
    return frame[np.ix_(ri, ci)]

def _half_block(frame, cols, rows):
    px    = _resize(frame, rows*2, cols)
    lines = []
    for r in range(rows):
        top, bot = px[r*2], px[r*2+1]
        parts = []
        for c in range(cols):
            tr,tg,tb = int(top[c,0]),int(top[c,1]),int(top[c,2])
            br,bg,bb = int(bot[c,0]),int(bot[c,1]),int(bot[c,2])
            parts.append(f"\033[38;2;{br};{bg};{bb}m\033[48;2;{tr};{tg};{tb}m▄")
        lines.append("".join(parts) + "\033[0m")
    return "\n".join(lines)

def _term_size(co=None, ro=None):
    ts = shutil.get_terminal_size(fallback=(80,24))
    return (co or ts.columns), (ro or max(1, ts.lines-1))

def _joint_targets(t):
    p = 2*math.pi*t/6.0
    return np.array([
        0.50*math.sin(p*0.8),
        -1.00+0.45*math.sin(p*1.0+0.3),
         1.40+0.35*math.sin(p*1.3+0.8),
        -1.20+0.40*math.sin(p*1.5+1.2),
         0.60*math.sin(p*1.1+0.5),
         1.00*math.sin(p*0.9+0.2),
    ])

def main():
    ap = argparse.ArgumentParser(description="UR5 half-block truecolor viewer")
    ap.add_argument("--fps",      type=float, default=20.0)
    ap.add_argument("--cols",     type=int,   default=None)
    ap.add_argument("--rows",     type=int,   default=None)
    ap.add_argument("--cam",      default="default", choices=list(_CAMERAS))
    ap.add_argument("--render-w", type=int,   default=320)
    ap.add_argument("--render-h", type=int,   default=240)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_string(_UR5_XML)
    data  = mujoco.MjData(model)
    data.qpos[:6] = [0.0, -1.0, 1.4, -1.2, 0.6, 0.0]
    mujoco.mj_forward(model, data)

    try:
        renderer = mujoco.Renderer(model, height=args.render_h, width=args.render_w)
    except mujoco.FatalError as e:
        print(f"OpenGL error: {e}")
        print("Termux:  pkg install mesa  then retry")
        print("Linux:   MUJOCO_GL=osmesa python3 ur5_termux.py")
        sys.exit(1)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cfg = _CAMERAS[args.cam]
    cam.azimuth, cam.elevation, cam.distance = cfg["azimuth"], cfg["elevation"], cfg["distance"]
    cam.lookat[:] = cfg["lookat"]

    period  = 1.0 / max(args.fps, 1.0)
    cols, rows = _term_size(args.cols, args.rows)
    running, first, sim_time = True, True, 0.0

    sys.stdout.write("\033[?25l"); sys.stdout.flush()   # hide cursor

    def _quit(s, f):
        nonlocal running; running = False
    old = signal.signal(signal.SIGINT, _quit)

    print(f"UR5 | {cols}×{rows} | {args.fps} FPS | Ctrl-C to quit")
    time.sleep(0.4)

    try:
        while running:
            t0 = time.perf_counter()
            sim_time += period
            data.qpos[:6] = _joint_targets(sim_time)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            frame = renderer.render()
            cols, rows = _term_size(args.cols, args.rows)
            s = _half_block(frame, cols, rows)
            sys.stdout.write("\033[2J\033[H" if first else "\033[H")
            sys.stdout.write(s + "\033[0m"); sys.stdout.flush()
            first = False
            gap = period - (time.perf_counter() - t0)
            if gap > 0: time.sleep(gap)
    finally:
        signal.signal(signal.SIGINT, old)
        sys.stdout.write("\033[?25h"); sys.stdout.flush()   # restore cursor
        renderer.close()
        print()

if __name__ == "__main__":
    main()
