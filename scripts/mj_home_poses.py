"""Reads the 'home' (first) keyframe of every MuJoCo Menagerie model that was converted to USD and writes the joint values to poses.json (CPU only).
python mj_home_poses.py MENAGERIE_DIR USD_MENAGERIE_DIR poses.json        poses.json: {robot_dir: {joint_name: value}}"""
import glob, json, os, sys
import mujoco
men, usd, out = [os.path.expanduser(a) for a in sys.argv[1:4]]; res = {}
for d in sorted(glob.glob(usd + "/*/")):
    name = os.path.basename(d.rstrip("/")); stems = [os.path.splitext(os.path.basename(f))[0] for f in glob.glob(d + "*.usda")]
    cands = [f"{men}/{name}/{s}.xml" for s in stems] + [f"{men}/{name}/scene.xml"] + sorted(glob.glob(f"{men}/{name}/*.xml"))
    for x in cands:
        if not os.path.exists(x): continue
        try: m = mujoco.MjModel.from_xml_path(x)
        except Exception: continue
        if m.nkey == 0: continue
        q = m.key_qpos[0]; pose = {}
        for j in range(m.njnt):
            if m.jnt_type[j] in (2, 3): pose[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = float(q[m.jnt_qposadr[j]])
        res[name] = pose; print(name, "keyframe from", os.path.basename(x), len(pose), "joints"); break
    else: print(name, "no keyframe found")
json.dump(res, open(out, "w"), indent=1)
