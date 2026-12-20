#!/usr/bin/env python3
"""Render still pictures of MuJoCo Menagerie robots on the CPU (osmesa).

Usage: python3 mujoco_stills.py [robot ...]
Output: ~/isaac_demos/mujoco_stills/<robot>_<angle>.png (1920x1080)
"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import mujoco
from PIL import Image

HOME = os.path.expanduser("~")
MENAGERIE = f"{HOME}/mujoco_menagerie"
FLOOR_TEX = f"{HOME}/isaac_demos/scenes/polyhaven_textures/laminate_floor_02_diff_1k.png"
OUT = f"{HOME}/isaac_demos/mujoco_stills"
W, H = 1920, 1080
FILL = 0.62
FOVY = 40.0

ROBOTS = {
    "op3": f"{MENAGERIE}/robotis_op3/scene.xml",
    "omx": f"{HOME}/isaac_demos/scenes/usd_omx/src/omx_f.xml",
    "go2": f"{MENAGERIE}/unitree_go2/scene.xml",
    "spot": f"{MENAGERIE}/boston_dynamics_spot/scene.xml",
    "h1": f"{MENAGERIE}/unitree_h1/scene.xml",
    "g1": f"{MENAGERIE}/unitree_g1/scene.xml",
    "panda": f"{MENAGERIE}/franka_emika_panda/scene.xml",
    "ur5e": f"{MENAGERIE}/universal_robots_ur5e/scene.xml",
    "gen3": f"{MENAGERIE}/kinova_gen3/scene.xml",
    "shadow_hand": f"{MENAGERIE}/shadow_hand/scene_right.xml",
    "aloha": f"{MENAGERIE}/aloha/scene.xml",
}
# (name, azimuth, elevation); azimuth is the viewing direction, robot front = +x
ANGLES = [("front34", 150, -18), ("side", 90, -12), ("back34", 30, -18)]


def build(path):
    spec = mujoco.MjSpec.from_file(path)
    # drop existing floors and skyboxes, lights
    for g in list(spec.worldbody.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX or t.name in ("groundplane",):
            spec.delete(t)
    for m in list(spec.materials):
        if m.name in ("groundplane",):
            spec.delete(m)
    for l in list(spec.worldbody.lights):
        spec.delete(l)
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = H
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.rgba.haze = [0.93, 0.95, 0.98, 1]
    spec.visual.rgba.fog = [0.93, 0.95, 0.98, 1]
    spec.visual.map.haze = 0.85
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 50
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                           rgb1=[0.62, 0.74, 0.90], rgb2=[0.93, 0.95, 0.98],
                           width=512, height=3072)
    tex = spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           file=FLOOR_TEX)
    mat = spec.add_material(name="floor_mat", texuniform=True, texrepeat=[2, 2], rgba=[0.82, 0.82, 0.82, 1],
                            reflectance=0.12, specular=0.2, shininess=0.3)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    return spec


def pick_pose(model, data):
    if model.nkey:
        key = 0
        for i in range(model.nkey):
            if "home" in model.key(i).name.lower():
                key = i
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)


def bbox(model, data):
    pts = []
    for i in range(model.ngeom):
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if model.geom_rgba[i][3] == 0:
            continue
        if model.geom_group[i] not in (0, 1, 2):
            continue
        R = data.geom_xmat[i].reshape(3, 3)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[i]
            a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
            v = model.mesh_vert[a:a + n]
            pts.append(v @ R.T + data.geom_xpos[i])
            continue
        c = model.geom_aabb[i][:3]
        h = model.geom_aabb[i][3:]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(data.geom_xpos[i] + R @ (c + h * np.array([sx, sy, sz])))
    pts = np.vstack([np.atleast_2d(p) for p in pts])
    return pts.min(0), pts.max(0), pts


def corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def frame_distance(lo, hi, az, el, pts):
    """Return lookat and distance so the bbox fills FILL of the frame."""
    look = (lo + hi) / 2
    a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    t = np.tan(np.radians(FOVY) / 2)
    asp = W / H
    C = pts - look

    def fill(d):
        z = d + C @ fwd
        sx = (C @ right) / (z * t * asp)
        sy = (C @ up) / (z * t)
        return max(sx.max() - sx.min(), sy.max() - sy.min()) / 2, (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2
    d_lo, d_hi = 0.05, 100.0
    for _ in range(60):
        d = (d_lo + d_hi) / 2
        if fill(d)[0] > FILL:
            d_lo = d
        else:
            d_hi = d
    d = (d_lo + d_hi) / 2
    # re-centre the look-at so the projected box is centred
    _, cx, cy = fill(d)
    look = look + right * cx * d * t * asp + up * cy * d * t
    return look, d


def render(name):
    path = ROBOTS[name]
    spec = build(path)
    # first pass compile to size the scene
    model = spec.compile()
    data = mujoco.MjData(model)
    pick_pose(model, data)
    lo, hi, _ = bbox(model, data)
    size = hi - lo
    ext = float(np.linalg.norm(size))
    # add floor sized from the robot, resting on its lowest point
    spec.worldbody.add_geom(name="stills_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[ext * 15, ext * 15, 0.05], material="floor_mat",
                            pos=[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    cx = (lo[0] + hi[0]) / 2; cy = (lo[1] + hi[1]) / 2
    # key light with shadows, and a soft fill
    key = spec.worldbody.add_light(name="key", pos=[cx + ext * 1.2, cy - ext * 1.0, hi[2] + ext * 2.0],
                                   dir=[-0.5, 0.4, -1.0], castshadow=True,
                                   diffuse=[0.55, 0.53, 0.5], specular=[0.2, 0.2, 0.2])
    key.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    spec.worldbody.add_light(name="fill", pos=[cx - ext, cy + ext, hi[2] + ext],
                             dir=[0.5, -0.5, -1], castshadow=False,
                             diffuse=[0.3, 0.33, 0.4], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    # fog distances are multiples of stat.extent; give them in robot-size units
    spec.visual.map.fogstart = ext * 2.5 / model.stat.extent
    spec.visual.map.fogend = ext * 9 / model.stat.extent
    model = spec.compile()
    data = mujoco.MjData(model)
    pick_pose(model, data)
    lo, hi, pts = bbox(model, data)
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    model.vis.global_.fovy = FOVY
    os.makedirs(OUT, exist_ok=True)
    for an, az, el in ANGLES:
        look, d = frame_distance(lo, hi, az, el, pts)
        cam.lookat[:] = look
        cam.distance = d
        cam.azimuth = az
        cam.elevation = el
        renderer.update_scene(data, cam)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
        img = renderer.render()
        Image.fromarray(img).save(f"{OUT}/{name}_{an}.png")
        print(f"{name} {an}: dist={d:.2f} mean={img.mean():.1f}", flush=True)
    renderer.close()


if __name__ == "__main__":
    names = sys.argv[1:] or list(ROBOTS)
    for n in names:
        try:
            render(n)
        except Exception as ex:
            print(f"FAILED {n}: {type(ex).__name__}: {ex}", flush=True)
