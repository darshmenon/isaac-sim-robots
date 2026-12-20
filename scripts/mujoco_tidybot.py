"""Stanford TidyBot (Kinova Gen3 arm + Robotiq 2F-85 on a wheeled base, MuJoCo Menagerie, MIT) drives to a table, picks a cube and places it, in a furnished room.
Scripted: damped least squares IK for the arm, position targets for the base. No learned policy. MUJOCO_GL=osmesa, CPU only.
  python3 mujoco_tidybot.py --out DIR [--size 1280 720]"""
import argparse, os, subprocess, sys
import numpy as np, mujoco
from PIL import Image
os.environ.setdefault("MUJOCO_GL", "osmesa")
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.expanduser("~/isaac_demos/mujoco_tidybot")); ap.add_argument("--size", type=int, nargs=2, default=(1280, 720)); ap.add_argument("--log", default=""); ap.add_argument("--stills", action="store_true"); ap.add_argument("--norender", action="store_true"); ap.add_argument("--every", type=int, default=14); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MEN = os.path.expanduser("~/mujoco_menagerie/stanford_tidybot"); TEX = os.path.expanduser("~/isaac_demos/scenes/polyhaven_textures")
spec = mujoco.MjSpec.from_file(MEN + "/scene.xml")
for t in list(spec.textures):
    if t.name == "groundplane": pass
T, G = mujoco.mjtTexture, mujoco.mjtGeom
spec.add_texture(name="floortex", type=T.mjTEXTURE_2D, file=TEX + "/laminate_floor_02_diff_1k.png")
spec.add_texture(name="woodtex", type=T.mjTEXTURE_2D, file=TEX + "/laminate_floor_02_diff_1k.png")
fm = spec.add_material(name="floor2", reflectance=0.0); fm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floortex"; fm.texrepeat = [3, 3]; fm.texuniform = True
wm = spec.add_material(name="wood", specular=0.1, rgba=[0.75, 0.6, 0.48, 1]); wm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "woodtex"; wm.texrepeat = [1, 1]; wm.texuniform = True
for g in spec.geoms:
    if g.name == "floor": g.material = "floor2"; g.size = [8, 8, 0.05]
W = spec.worldbody
def box(name, pos, size, rgba=None, mat=None, collide=True):
    g = W.add_geom(); g.name = name; g.type = G.mjGEOM_BOX; g.pos = pos; g.size = size
    if mat: g.material = mat
    else: g.rgba = rgba
    if not collide: g.contype = 0; g.conaffinity = 0
TOP = 0.46
box("table_top", [1.3, 0, TOP - 0.02], [0.45, 0.7, 0.02], mat="wood")
for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]): box(f"leg{i}", [1.3 + sx * 0.40, sy * 0.65, (TOP - 0.04) / 2], [0.025, 0.025, (TOP - 0.04) / 2], rgba=[0.35, 0.25, 0.16, 1])
box("wall_back", [3.2, 0, 1.2], [0.05, 4, 1.2], rgba=[0.93, 0.91, 0.87, 1], collide=False); box("wall_left", [0, 3.2 * 1.0, 1.2], [4, 0.05, 1.2], rgba=[0.9, 0.88, 0.84, 1], collide=False)
box("shelf", [3.05, -2.4, 0.9], [0.15, 0.6, 0.9], rgba=[0.55, 0.40, 0.26, 1], collide=False)
box("sofa_block", [0.6, 2.6, 0.3], [0.9, 0.4, 0.3], rgba=[0.32, 0.36, 0.42, 1], collide=False)
cb = W.add_body(); cb.name = "cube"; cb.pos = [1.05, 0.0, TOP + 0.03]; cb.add_freejoint()
cg = cb.add_geom(); cg.type = G.mjGEOM_BOX; cg.size = [0.028, 0.028, 0.028]; cg.rgba = [0.85, 0.12, 0.1, 1]; cg.mass = 0.05; cg.friction = [2.0, 0.01, 0.001]
L = W.add_light(); L.pos = [1.0, -1.0, 3.0]; L.dir = [0.1, 0.3, -1]; L.castshadow = True; L.diffuse = [0.7, 0.7, 0.68]
m = spec.compile(); d = mujoco.MjData(m)
m.vis.global_.offwidth, m.vis.global_.offheight = a.size; m.vis.quality.shadowsize = 4096; m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.35
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pinch_site"); cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
d.qpos[m.jnt_qposadr[m.body_jntadr[cube]]:][:7] = [1.05, 0.0, TOP + 0.03, 1, 0, 0, 0]; mujoco.mj_forward(m, d)  # the keyframe reset put the cube at the origin
ARM = list(range(3, 10)); cube_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.joint(m.body_jntadr[cube]).name)]
def ik(base, q0, target, iters=300):
    di = mujoco.MjData(m); di.qpos[:] = d.qpos; di.qpos[:3] = base; di.qpos[3:10] = q0; q = q0.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        di.qpos[3:10] = q; mujoco.mj_forward(m, di)
        pe = target - di.site_xpos[site]; z = di.site_xmat[site].reshape(3, 3)[:, 2]; re = np.cross(z, [0, 0, -1])
        if np.linalg.norm(pe) < 2e-3 and np.linalg.norm(re) < 2e-2: break
        mujoco.mj_jacSite(m, di, jp, jr, site); J = np.vstack([jp[:, ARM], jr[:, ARM]]); e = np.r_[pe, 0.6 * re]
        q = q + np.linalg.solve(J.T @ J + 1e-3 * np.eye(7), J.T @ e) * 0.5
    return q
LOG = []; frames = []; r = mujoco.Renderer(m, a.size[1], a.size[0]); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [1.1, 0, 0.55]; cam.distance, cam.azimuth, cam.elevation = 2.3, 125, -20
step_n = [0]
def run(base, q, grip, secs, tag=''):
    n = int(secs / m.opt.timestep); b0 = d.ctrl[:3].copy(); q0 = d.ctrl[3:10].copy(); g0 = d.ctrl[10]
    for i in range(n):
        s = min(1.0, (i + 1) / n); s = s * s * (3 - 2 * s)
        d.ctrl[:3] = b0 + (base - b0) * s; d.ctrl[3:10] = q0 + (q - q0) * s; d.ctrl[10] = g0 + (grip - g0) * s
        mujoco.mj_step(m, d); step_n[0] += 1
        if a.log and step_n[0] % 10 == 0: LOG.append(np.r_[d.time, d.qpos[:18], d.qpos[cube_qadr:cube_qadr + 7]])
        if step_n[0] % a.every == 0 and not a.norender and not a.stills:
            cam.lookat[:] = [0.6 * d.qpos[0] + 0.45, 0.6 * d.qpos[1], 0.55]; r.update_scene(d, cam); frames.append(r.render().copy())
_run = run; _ph = [0]
def run(base, q, grip, secs):
    _run(base, q, grip, secs); _ph[0] += 1
    if a.stills and _ph[0] in (4, 5, 6, 7, 8, 11):
        sc = mujoco.MjvCamera(); sc.lookat[:] = d.site_xpos[site] * [1, 1, 1] + [0.05, 0, -0.12]; sc.distance, sc.azimuth, sc.elevation = 1.15, 128, -17
        r.update_scene(d, sc); Image.fromarray(r.render()).save(os.path.join(a.out, f'tidybot_hero_{_ph[0]:02d}.png'))
    if a.norender: mujoco.mj_forward(m, d); print(f'cube {d.xpos[cube].round(3)} pinch {d.site_xpos[site].round(3)} grip {grip} base {d.qpos[:3].round(2)}')
home = d.qpos[3:10].copy(); d.ctrl[:3] = [0, 0, 0]; d.ctrl[3:10] = home; d.ctrl[10] = 0
cp = np.array([1.05, 0.0, TOP + 0.03]); base = np.array([0.40, 0.0, 0.0])
run(np.zeros(3), home, 0, 0.8); run(base, home, 0, 3.0)
mujoco.mj_forward(m, d)
q1 = ik(base, home, cp + [0, 0, 0.16]); q2 = ik(base, q1, cp + [0, 0, 0.012])
run(base, q1, 0, 2.0); run(base, q2, 0, 1.5); run(base, q2, 255, 1.2); run(base, q1, 255, 1.5)
place = np.array([1.0, 0.22, TOP + 0.04]); q3 = ik(base, q1, place + [0, 0, 0.14]); q4 = ik(base, q3, place + [0, 0, 0.012])
run(base, q3, 255, 2.0); run(base, q4, 255, 1.2); run(base, q4, 0, 1.0); run(base, q3, 0, 1.2); run(base, home, 0, 1.5)
cz = d.xpos[cube]; ok = abs(cz[0] - place[0]) < 0.06 and abs(cz[1] - place[1]) < 0.06 and cz[2] > TOP
if a.log: np.savetxt(a.log, np.array(LOG), delimiter=",", fmt="%.5f")
print("cube final", cz.round(3), "placed" if ok else "NOT at place target", "frames", len(frames))
fd = os.path.join(a.out, "frames"); os.makedirs(fd, exist_ok=True)
for i, f in enumerate(frames): Image.fromarray(f).save(os.path.join(fd, f"f_{i:05d}.jpg"), quality=90)
mp4 = os.path.join(a.out, "tidybot_pick_place.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(fd, "f_%05d.jpg"), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", mp4], check=True)
import shutil; shutil.rmtree(fd); print("wrote", mp4, os.path.getsize(mp4) // 1024, "KB")
