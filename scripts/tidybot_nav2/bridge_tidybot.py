"""ROS 2 bridge for the TidyBot in MuJoCo. Steps the simulation, publishes /clock, /odom, /tf (odom to base_link) and /scan (lidar), and moves the wheeled base from /cmd_vel
(speed and turn rate, so Nav2 treats it like a differential drive). Odometry is the true simulator pose, not an estimate.
When the string "pick_place" arrives on /arm_cmd, the bridge runs a scripted arm sequence with damped least squares inverse kinematics (picks the cube, places it at the target)
and answers on /arm_status. The motion is logged to a CSV in the same layout as the MuJoCo TidyBot log so it can be replayed and rendered later.
Run after sourcing ROS 2 Humble:  python3 bridge_tidybot.py --log poses.csv"""
import argparse, math, os, sys, time, json
import numpy as np, mujoco
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TransformStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tidybot_scene as S
N_RAYS, MAX_RANGE, ARM = 360, 6.0, list(range(3, 10))
DOCK = (0.40, 0.0, 0.0)
PLACE = np.array([1.0, 0.22, S.TOP + 0.04])

class Bridge(Node):
    def __init__(self, a):
        super().__init__("tidybot_bridge", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, False)])
        self.m = S.build((320, 240)); self.d = mujoco.MjData(self.m); S.reset(self.m, self.d)
        self.bl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link"); self.cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        self.cqadr = self.m.jnt_qposadr[self.m.body_jntadr[self.cube]]
        self.tgt = np.array(S.START, float); self.cmd = (0.0, 0.0); self.last_cmd = -10.0; self.plan = []; self.n = 0
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10); self.create_subscription(String, "/arm_cmd", self.on_arm, 10)
        self.clock_pub = self.create_publisher(Clock, "/clock", 10); self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.status_pub = self.create_publisher(String, "/arm_status", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.tf = TransformBroadcaster(self); self.angles = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)
        self.dt = self.m.opt.timestep; self.logf = open(a.log, "w") if a.log else None; self.log_rows = 0
        self.home = self.d.qpos[3:10].copy(); self.dock = None

    def on_cmd(self, msg): self.cmd = (msg.linear.x, msg.angular.z); self.last_cmd = self.d.time

    def pose(self): return self.d.qpos[0], self.d.qpos[1], self.d.qpos[2]

    def scan(self):
        x, y, yaw = self.pose(); org = np.array([x, y, 0.15]); a = self.angles + yaw
        vec = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1).ravel(); dist = np.zeros(N_RAYS); gid = np.zeros(N_RAYS, dtype=np.int32)
        mujoco.mj_multiRay(self.m, self.d, org, vec, None, 1, self.bl, gid, dist, None, N_RAYS, MAX_RANGE)
        return np.where((dist < 0) | (dist > MAX_RANGE), float("inf"), dist)

    def ik(self, base, q0, target, iters=300):
        m = self.m; di = mujoco.MjData(m); di.qpos[:] = self.d.qpos; di.qpos[:3] = base; q = q0.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        for _ in range(iters):
            di.qpos[3:10] = q; mujoco.mj_forward(m, di)
            pe = target - di.site_xpos[self.site]; z = di.site_xmat[self.site].reshape(3, 3)[:, 2]; re = np.cross(z, [0, 0, -1])
            if np.linalg.norm(pe) < 2e-3 and np.linalg.norm(re) < 2e-2: break
            mujoco.mj_jacSite(m, di, jp, jr, self.site); J = np.vstack([jp[:, ARM], jr[:, ARM]]); e = np.r_[pe, 0.6 * re]
            q = q + np.linalg.solve(J.T @ J + 1e-3 * np.eye(7), J.T @ e) * 0.5
        di.qpos[3:10] = q; mujoco.mj_forward(m, di); return q, float(np.linalg.norm(target - di.site_xpos[self.site]))

    def on_arm(self, msg):
        if msg.data != "pick_place" or self.plan or self.dock: return
        base = np.array(DOCK); self.dock = [self.d.qpos[:3].copy(), base, int(1.5 / self.dt), 0]  # short trim from where Nav2 stopped (within about 10 cm) to the exact pose the arm sequence was planned for
        cp = self.d.xpos[self.cube].copy(); home = self.d.qpos[3:10].copy(); errs = []
        q1, e1 = self.ik(base, home, cp + [0, 0, 0.16]); q2, e2 = self.ik(base, q1, cp + [0, 0, 0.012])
        q3, e3 = self.ik(base, q1, PLACE + [0, 0, 0.14]); q4, e4 = self.ik(base, q3, PLACE + [0, 0, 0.012])
        self.ik_err = [round(e, 4) for e in (e1, e2, e3, e4)]; self.get_logger().info(f"arm IK errors (m) {self.ik_err} from base {base.round(3)} cube {cp.round(3)}")
        steps = [(q1, 0, 2.0), (q2, 0, 1.5), (q2, 255, 1.2), (q1, 255, 1.5), (q3, 255, 2.0), (q4, 255, 1.2), (q4, 0, 1.0), (q3, 0, 1.2), (home, 0, 1.5)]
        cur_q, cur_g = self.d.ctrl[3:10].copy(), float(self.d.ctrl[10])
        for q, g, secs in steps:
            self.plan.append([cur_q, cur_g, q, float(g), int(secs / self.dt), 0]); cur_q, cur_g = q, float(g)

    def arm_step(self):
        if self.dock:
            p0, p1, n, i = self.dock; i += 1; sm = min(1.0, i / n); sm = sm * sm * (3 - 2 * sm); self.tgt[:] = p0 + (p1 - p0) * sm; self.dock[3] = i
            if i >= n: self.dock = None
            return
        if not self.plan: return
        q0, g0, q1, g1, n, i = self.plan[0]; i += 1; s = min(1.0, i / n); s = s * s * (3 - 2 * s)
        self.d.ctrl[3:10] = q0 + (q1 - q0) * s; self.d.ctrl[10] = g0 + (g1 - g0) * s; self.plan[0][5] = i
        if i >= n:
            self.plan.pop(0)
            if not self.plan:
                c = self.d.xpos[self.cube]; ok = abs(c[0] - PLACE[0]) < 0.06 and abs(c[1] - PLACE[1]) < 0.06 and c[2] > S.TOP
                self.status_pub.publish(String(data=json.dumps({"done": True, "placed": bool(ok), "cube": [round(float(v), 3) for v in c], "ik_err": self.ik_err})))

    def step(self):
        v, w = self.cmd if self.d.time - self.last_cmd < 1.0 else (0.0, 0.0)
        x, y, yaw = self.pose(); self.tgt[2] += w * self.dt; self.tgt[0] += v * math.cos(yaw) * self.dt; self.tgt[1] += v * math.sin(yaw) * self.dt
        self.tgt[:2] = np.clip(self.tgt[:2], [x - 0.3, y - 0.3], [x + 0.3, y + 0.3]); self.tgt[2] = np.clip(self.tgt[2], yaw - 0.5, yaw + 0.5)  # the target never runs far ahead of the base
        self.d.ctrl[:3] = self.tgt; self.arm_step(); mujoco.mj_step(self.m, self.d); self.n += 1
        t = self.d.time; stamp = rclpy.time.Time(seconds=int(t), nanoseconds=int((t % 1) * 1e9)).to_msg()
        if self.n % 5 == 0:  # 40 Hz
            self.clock_pub.publish(Clock(clock=stamp)); x, y, yaw = self.pose(); q = (math.sin(yaw / 2), math.cos(yaw / 2))
            tr = TransformStamped(); tr.header.stamp = stamp; tr.header.frame_id = "odom"; tr.child_frame_id = "base_link"
            tr.transform.translation.x, tr.transform.translation.y = float(x), float(y); tr.transform.rotation.z, tr.transform.rotation.w = q
            self.tf.sendTransform(tr); od = Odometry(); od.header = tr.header; od.child_frame_id = "base_link"
            od.pose.pose.position.x, od.pose.pose.position.y = float(x), float(y); od.pose.pose.orientation.z, od.pose.pose.orientation.w = q
            c, s = math.cos(yaw), math.sin(yaw); vx, vy = self.d.qvel[0], self.d.qvel[1]
            od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.angular.z = float(c * vx + s * vy), float(-s * vx + c * vy), float(self.d.qvel[2]); self.odom_pub.publish(od)
        if self.n % 25 == 0:  # 8 Hz lidar
            sc = LaserScan(); sc.header.stamp = stamp; sc.header.frame_id = "base_link"
            sc.angle_min, sc.angle_max, sc.angle_increment = -math.pi, math.pi - 2 * math.pi / N_RAYS, 2 * math.pi / N_RAYS
            sc.range_min, sc.range_max = 0.05, MAX_RANGE; sc.ranges = [float(r) for r in self.scan()]; self.scan_pub.publish(sc)
        if self.logf and self.n % 10 == 0:
            self.logf.write(f"{self.d.time:.3f}," + ",".join(f"{v:.5f}" for v in np.r_[self.d.qpos[:18], self.d.qpos[self.cqadr:self.cqadr + 7]]) + "\n"); self.log_rows += 1

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--log", default=""); ap.add_argument("--speed", type=float, default=0.4, help="real-time factor; below 1 keeps Nav2 in step on a busy machine"); a, _ = ap.parse_known_args()
    rclpy.init(); node = Bridge(a); t0 = time.time()
    try:
        while rclpy.ok():
            node.step(); rclpy.spin_once(node, timeout_sec=0.0)
            ahead = node.d.time / a.speed - (time.time() - t0)
            if ahead > 0.002: time.sleep(ahead)
    except KeyboardInterrupt: pass
    if node.logf: node.logf.close()
    node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
