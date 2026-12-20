"""Computes world poses of every TidyBot body for each row of the MuJoCo log, so Isaac can just draw the links in place without simulating joints."""
import mujoco, numpy as np, os
MEN = os.path.expanduser("~/mujoco_menagerie/stanford_tidybot")
m = mujoco.MjModel.from_xml_path(MEN + "/scene.xml"); d = mujoco.MjData(m)
log = np.loadtxt(os.path.expanduser("~/isaac_demos/scenes/tidybot_usd/qpos_log.csv"), delimiter=",", skiprows=0)
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
P = np.zeros((len(log), m.nbody, 3)); Q = np.zeros((len(log), m.nbody, 4))
for r, row in enumerate(log):
    d.qpos[:18] = row[1:19]; mujoco.mj_kinematics(m, d); P[r] = d.xpos; Q[r] = d.xquat
np.savez(os.path.expanduser("~/isaac_demos/scenes/tidybot_usd/link_poses.npz"), names=np.array(names), parent=m.body_parentid, P=P, Q=Q)
print(len(log), "rows", m.nbody, "bodies", names[:12])
