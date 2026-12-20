"""Builds the furnished TidyBot room in MuJoCo (same scene as ../mujoco_tidybot.py) with solid walls, furniture and a crate, so Nav2 has something to plan around.
Shared by the Nav2 bridge and the replay renderer. The same obstacles are drawn into the Nav2 map by make_map.py."""
import os
import numpy as np, mujoco
MEN = os.path.expanduser("~/mujoco_menagerie/stanford_tidybot"); TEX = os.path.expanduser("~/isaac_demos/scenes/polyhaven_textures")
TOP = 0.46; START = (-2.2, -1.6, 0.0)
# solid obstacles seen by the lidar and drawn in the map: (name, centre x, centre y, size x, size y, height)
OBST = [("table_top", 1.3, 0.0, 0.9, 1.4, None), ("crate", -0.9, -0.45, 0.5, 0.5, 0.45), ("sofa_block", 0.6, 2.6, 1.8, 0.8, 0.6), ("shelf", 3.05, -2.4, 0.3, 1.2, 1.8),
        ("wall_e", 3.5, 0.0, 0.1, 7.1, 2.4), ("wall_w", -3.5, 0.0, 0.1, 7.1, 2.4), ("wall_n", 0.0, 3.5, 7.1, 0.1, 2.4), ("wall_s", 0.0, -3.5, 7.1, 0.1, 2.4)]

def build(size=(1280, 720)):
    G, T = mujoco.mjtGeom, mujoco.mjtTexture
    spec = mujoco.MjSpec.from_file(MEN + "/scene.xml")
    spec.add_texture(name="floortex", type=T.mjTEXTURE_2D, file=TEX + "/laminate_floor_02_diff_1k.png")
    fm = spec.add_material(name="floor2", reflectance=0.0); fm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floortex"; fm.texrepeat = [3, 3]; fm.texuniform = True
    wm = spec.add_material(name="wood", specular=0.1, rgba=[0.75, 0.6, 0.48, 1]); wm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floortex"; wm.texrepeat = [1, 1]; wm.texuniform = True
    for g in spec.geoms:
        if g.name == "floor": g.material = "floor2"; g.size = [8, 8, 0.05]
    W = spec.worldbody
    def box(name, pos, sz, rgba=None, mat=None, collide=True):
        g = W.add_geom(); g.name = name; g.type = G.mjGEOM_BOX; g.pos = pos; g.size = sz
        if mat: g.material = mat
        else: g.rgba = rgba
        if not collide: g.contype = 0; g.conaffinity = 0
    box("table_top", [1.3, 0, TOP - 0.02], [0.45, 0.7, 0.02], mat="wood")
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]): box(f"leg{i}", [1.3 + sx * 0.40, sy * 0.65, (TOP - 0.04) / 2], [0.025, 0.025, (TOP - 0.04) / 2], rgba=[0.35, 0.25, 0.16, 1])
    cols = {"wall_e": [0.93, 0.91, 0.87, 1], "wall_w": [0.9, 0.88, 0.84, 1], "wall_n": [0.9, 0.88, 0.84, 1], "wall_s": [0.93, 0.91, 0.87, 1],
            "sofa_block": [0.32, 0.36, 0.42, 1], "shelf": [0.55, 0.40, 0.26, 1], "crate": [0.62, 0.5, 0.36, 1]}
    for n, x, y, sx, sy, h in OBST:
        if n in cols: box(n, [x, y, (h or 1) / 2], [sx / 2, sy / 2, (h or 1) / 2], rgba=cols[n])
    cb = W.add_body(); cb.name = "cube"; cb.pos = [1.05, 0.0, TOP + 0.03]; cb.add_freejoint()
    cg = cb.add_geom(); cg.type = G.mjGEOM_BOX; cg.size = [0.028, 0.028, 0.028]; cg.rgba = [0.85, 0.12, 0.1, 1]; cg.mass = 0.05; cg.friction = [2.0, 0.01, 0.001]
    gm = W.add_geom(); gm.name = "goal_mark"; gm.type = G.mjGEOM_CYLINDER; gm.pos = [0.38, 0, 0.002]; gm.size = [0.25, 0.002, 0]; gm.rgba = [0.3, 0.9, 0.5, 1]; gm.contype = 0; gm.conaffinity = 0
    L = W.add_light(); L.pos = [0.0, -1.0, 3.0]; L.dir = [0.1, 0.3, -1]; L.castshadow = True; L.diffuse = [0.7, 0.7, 0.68]
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = size; m.vis.quality.shadowsize = 4096; m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.35
    return m

def reset(m, d):
    mujoco.mj_resetDataKeyframe(m, d, 0); cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    d.qpos[m.jnt_qposadr[m.body_jntadr[cube]]:][:7] = [1.05, 0.0, TOP + 0.03, 1, 0, 0, 0]
    d.qpos[:3] = START; d.ctrl[:3] = START; d.ctrl[3:10] = d.qpos[3:10]; d.ctrl[10] = 0; mujoco.mj_forward(m, d)
