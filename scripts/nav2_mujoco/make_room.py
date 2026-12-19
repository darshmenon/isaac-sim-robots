"""Builds the Jetbot room as a MuJoCo model (room.xml) and a Nav2 map (map.pgm + map.yaml), so Nav2 can drive a differential-drive robot in MuJoCo.
Same walls and obstacles as ../jetbot_planned_nav.py. Run: python3 make_room.py [--out DIR]"""
import argparse, os
import numpy as np

OBST = [(0, 4.05, 8.2, .1), (0, -4.05, 8.2, .1), (4.05, 0, .1, 8.2), (-4.05, 0, .1, 8.2), (-1.5, -1.2, 0.5, 2.6), (1.4, 1.0, 2.6, 0.5), (1.8, -2.3, 0.9, 0.9), (-2.6, 2.4, 1.6, 0.5), (0.2, -3.0, 0.5, 0.9)]  # centre x, y, size x, size y (m)
GOALS = [(3.2, -3.2), (3.2, 3.2), (-3.2, 3.2)]
START = (-3.2, -3.2)
RES = 0.05; HALF = 4.5  # map covers -4.5..4.5 m


MOVERS = [(3.2, 0.0, 0.0, 1.6, 0.25, 0.0), (0.0, 3.2, 2.0, 0.0, 0.25, 2.0)]  # start x, start y, patrol half-length in x, in y, speed (m/s), phase (rad); the box patrols +/- half-length around its start


def room_xml(dynamic=False):
    movers = "\n".join(f'    <body name="mover{i}" mocap="true" pos="{x} {y} 0.25"><geom type="box" size="0.2 0.2 0.25" rgba="0.95 0.55 0.2 1"/></body>' for i, (x, y, hx, hy, v, ph) in enumerate(MOVERS)) if dynamic else ""
    boxes = "\n".join(f'    <geom name="obst{i}" type="box" pos="{x} {y} 0.25" size="{w/2} {d/2} 0.25" rgba="0.55 0.62 0.8 1"/>' for i, (x, y, w, d) in enumerate(OBST))
    return f"""<mujoco model="nav_room">
  <option timestep="0.005" integrator="implicitfast"/>
  <visual><global offwidth="1920" offheight="1080"/><headlight ambient="0.55 0.55 0.55" diffuse="0.5 0.5 0.5"/><rgba haze="0.85 0.92 0.98 1"/></visual>
  <asset><texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.92 0.96 1.0" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.55 0.75 0.85" rgb2="0.5 0.7 0.8" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="40 40" reflectance="0"/></asset>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="14 14 0.1" material="floor"/>
{boxes}
{movers}
    <body name="base" pos="{START[0]} {START[1]} 0.06">
      <freejoint name="root"/>
      <geom name="chassis" type="box" size="0.15 0.10 0.04" mass="2" rgba="0.95 0.95 0.97 1"/>
      <geom name="mast" type="cylinder" pos="-0.05 0 0.08" size="0.012 0.05" mass="0.05" rgba="0.9 0.5 0.1 1" contype="0" conaffinity="0"/>
      <geom name="caster" type="sphere" pos="0.12 0 -0.035" size="0.025" friction="0.01" mass="0.05" rgba="0.3 0.3 0.3 1"/>
      <body name="wl" pos="-0.02 0.12 -0.01"><joint name="jl" type="hinge" axis="0 1 0" armature="0.01" damping="0.02"/><geom type="cylinder" euler="90 0 0" size="0.05 0.015" mass="0.1" friction="1.2" rgba="0.05 0.05 0.05 1"/></body>
      <body name="wr" pos="-0.02 -0.12 -0.01"><joint name="jr" type="hinge" axis="0 1 0" armature="0.01" damping="0.02"/><geom type="cylinder" euler="90 0 0" size="0.05 0.015" mass="0.1" friction="1.2" rgba="0.05 0.05 0.05 1"/></body>
    </body>
    <geom name="g0" type="cylinder" pos="{GOALS[0][0]} {GOALS[0][1]} 0.002" size="0.25 0.002" rgba="0.3 0.9 0.5 1" contype="0" conaffinity="0"/>
    <geom name="g1" type="cylinder" pos="{GOALS[1][0]} {GOALS[1][1]} 0.002" size="0.25 0.002" rgba="0.3 0.9 0.5 1" contype="0" conaffinity="0"/>
    <geom name="g2" type="cylinder" pos="{GOALS[2][0]} {GOALS[2][1]} 0.002" size="0.25 0.002" rgba="0.3 0.9 0.5 1" contype="0" conaffinity="0"/>
  </worldbody>
  <actuator><velocity name="al" joint="jl" kv="0.5"/><velocity name="ar" joint="jr" kv="0.5"/></actuator>
</mujoco>
"""


def write_map(out):
    n = int(2 * HALF / RES); img = np.full((n, n), 254, np.uint8)  # free
    for (x, y, w, d) in OBST:
        x0, x1 = int((x - w / 2 + HALF) / RES), int((x + w / 2 + HALF) / RES) + 1
        y0, y1 = int((y - d / 2 + HALF) / RES), int((y + d / 2 + HALF) / RES) + 1
        img[max(y0, 0):y1, max(x0, 0):x1] = 0
    img = img[::-1]  # image row 0 is the top (largest y)
    with open(os.path.join(out, "map.pgm"), "wb") as f:
        f.write(f"P5\n{n} {n}\n255\n".encode()); f.write(img.tobytes())
    with open(os.path.join(out, "map.yaml"), "w") as f:
        f.write(f"image: map.pgm\nmode: trinary\nresolution: {RES}\norigin: [{-HALF}, {-HALF}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--dynamic", action="store_true", help="add two moving boxes that patrol across the robot route"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "room.xml"), "w").write(room_xml(a.dynamic)); write_map(a.out)
    print("wrote room.xml, map.pgm, map.yaml in", os.path.abspath(a.out))
