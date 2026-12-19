"""Makes a good-looking copy of the Nav2 room for the video render (room_real.xml): the obstacle boxes are replaced by furniture meshes of the same footprint
(CC0 models from Poly Haven, see SOURCES.md), the floor and walls get textures. The copy is visual only: no extra joints, so a pose log from the plain room replays on it.
    python3 dress_room.py RUN_DIR      (needs RUN_DIR/room.xml; writes RUN_DIR/room_real.xml and RUN_DIR/real_assets/)"""
import os, re, shutil, sys
import numpy as np, trimesh
from PIL import Image
run = sys.argv[1]; MODELS = os.path.expanduser("~/isaac_demos/scenes/polyhaven_models"); TEX = os.path.expanduser("~/isaac_demos/scenes/polyhaven_textures")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from make_room import OBST
PLAN = {4: ("metal_office_desk", 90), 5: ("WoodenTable_01", 0), 6: ("SchoolDesk_01", 0), 7: ("Shelf_01", 0), 8: ("drawer_cabinet", 90)}
A = os.path.join(run, "real_assets"); os.makedirs(A, exist_ok=True)
xml = open(os.path.join(run, "room.xml")).read()

def load(model):
    d = os.path.join(MODELS, model); g = [f for f in os.listdir(d) if f.endswith(".gltf")][0]
    ms = trimesh.load(os.path.join(d, g), force="scene").dump()
    V = np.vstack([m.vertices for m in ms]); UV = np.vstack([m.visual.uv for m in ms]); n = 0; F = []
    for m in ms: F.append(m.faces + n); n += len(m.vertices)
    V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]  # y up -> z up
    tex = [f for f in os.listdir(os.path.join(d, "textures")) if "diff" in f][0]
    Image.open(os.path.join(d, "textures", tex)).convert("RGB").save(os.path.join(A, model + ".png"))
    return V, UV, np.vstack(F)

assets, geoms = [], []
for i, (model, rot) in PLAN.items():
    x, y, w, dpt = OBST[i]; V, UV, F = load(model); V = V - [(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min()]
    if rot: V = V @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T
    sx, sy = w / np.ptp(V[:, 0]), dpt / np.ptp(V[:, 1]); sz = min(np.sqrt(sx * sy), 1.4, 1.1 / np.ptp(V[:, 2])); V = V * [sx, sy, sz]
    name = f"f{i}"; p = os.path.join(A, name + ".obj")
    with open(p, "w") as f:
        for v in V: f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for u in UV: f.write("vt %.5f %.5f\n" % (u[0], 1 - u[1]))
        for t in F + 1: f.write("f " + " ".join(f"{k}/{k}" for k in t) + "\n")
    assets.append(f'<texture name="t{name}" type="2d" file="real_assets/{model}.png"/><material name="m{name}" texture="t{name}"/><mesh name="{name}" file="real_assets/{name}.obj"/>')
    geoms.append(f'<geom type="mesh" mesh="{name}" material="m{name}" pos="{x} {y} 0" contype="0" conaffinity="0"/>')
    xml = re.sub(rf'(<geom name="obst{i}"[^>]*?)rgba="[^"]*"', r'\1rgba="0 0 0 0"', xml)
for i in range(4): xml = re.sub(rf'(<geom name="obst{i}" type="box" pos="[^ ]+ [^ ]+) 0.25" size="([^ ]+) ([^ ]+) 0.25" rgba="[^"]*"', rf'\1 0.2" size="\2 \3 0.2" rgba="0.90 0.88 0.84 1"', xml)

# the robot: a MiR100 body (BSD-3, DFKI, copy kept in rosnav's meshes folder) scaled to the 0.3 m robot, wheels and old box hidden
MIR = os.path.expanduser("~/rosnav/src/rosnav_bot/meshes/mir100/visual/mir_100_base.stl")
if os.path.exists(MIR):
    shutil.copy(MIR, os.path.join(A, "mir_100_base.stl")); SC = 0.4
    assets.append(f'<mesh name="mirbase" file="real_assets/mir_100_base.stl" scale="{SC} {SC} {SC}"/><material name="mmir" rgba="0.93 0.30 0.12 1" specular="0.3"/>')
    xml = xml.replace('<freejoint name="root"/>', '<freejoint name="root"/>\n      <geom type="mesh" mesh="mirbase" material="mmir" pos="0 0 -0.06" contype="0" conaffinity="0"/>')
    for g in ("chassis", "mast", "caster"): xml = re.sub(rf'(<geom name="{g}"[^>]*?)rgba="[^"]*"', r'\1rgba="0 0 0 0"', xml)
    xml = re.sub(r'(<body name="w[lr]"[^\n]*?<geom type="cylinder"[^>]*?)rgba="[^"]*"', r'\1rgba="0 0 0 0"', xml)
shutil.copy(os.path.join(TEX, "laminate_floor_02_diff_1k.png"), os.path.join(A, "floor.png"))
assets.append('<texture name="tfloor" type="2d" file="real_assets/floor.png"/><material name="mfloor" texture="tfloor" texrepeat="3 3" texuniform="true" reflectance="0"/>')
xml = xml.replace('material="floor"', 'material="mfloor"').replace("</asset>", "\n".join(assets) + "</asset>")
xml = xml.replace('<geom name="floor"', "\n".join(geoms) + '\n    <geom name="floor"')
xml = xml.replace('<headlight ambient="0.55 0.55 0.55" diffuse="0.5 0.5 0.5"/>', '<headlight ambient="0.45 0.45 0.45" diffuse="0.45 0.45 0.45"/><quality shadowsize="4096"/>').replace('<light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>', '<light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>')
open(os.path.join(run, "room_real.xml"), "w").write(xml); print("wrote", os.path.join(run, "room_real.xml"))
