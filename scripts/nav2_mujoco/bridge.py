"""ROS 2 bridge for the MuJoCo room: steps the simulation and publishes /clock, /odom, /tf (odom to base_link) and /scan,
and drives the robot from /cmd_vel. Odometry is the true pose from the simulator, not an estimate. Optionally writes frames from a chase camera.
Run (after sourcing ROS 2 Humble):  python3 bridge.py --model room.xml [--frames DIR --every 6]"""
import argparse, math, os, sys, time
import numpy as np
import mujoco
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TransformStamped
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

WHEEL_R, HALF_TRACK = 0.05, 0.12
N_RAYS, MAX_RANGE = 360, 6.0


class Bridge(Node):
    def __init__(self, a):
        super().__init__("mujoco_bridge", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, False)])
        self.m = mujoco.MjModel.from_xml_path(a.model); self.d = mujoco.MjData(self.m)
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.cmd = (0.0, 0.0); self.last_cmd = time.time()
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.tf = TransformBroadcaster(self)
        self.angles = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)
        self.frames = a.frames; self.every = a.every; self.n = 0; self.saved = 0; self.renderer = None
        if self.frames:
            os.makedirs(self.frames, exist_ok=True)
            self.renderer = mujoco.Renderer(self.m, a.size[1], a.size[0])
            self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; self.cam.trackbodyid = self.base
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.6, -40, 90
        self.movers = []
        for i in range(2):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"mover{i}")
            if bid >= 0: self.movers.append((self.m.body_mocapid[bid], self.m.body_pos[bid].copy()))
        self.dt = self.m.opt.timestep; self.rate = a.speed
        self.logf = open(a.log, "w") if a.log else None
        if self.logf: self.logf.write("t," + ",".join(f"q{i}" for i in range(self.m.nq)) + "".join(f",m{i}x,m{i}y" for i in range(len(self.movers))) + "\n")

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z); self.last_cmd = time.time()

    def pose(self):
        x, y, _ = self.d.xpos[self.base]; w, qx, qy, qz = self.d.xquat[self.base]
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)); return x, y, yaw

    def scan(self):
        x, y, yaw = self.pose(); org = np.array([x, y, 0.14]); a = self.angles + yaw
        vec = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1).ravel()
        dist = np.zeros(N_RAYS); gid = np.zeros(N_RAYS, dtype=np.int32)
        mujoco.mj_multiRay(self.m, self.d, org, vec, None, 1, self.base, gid, dist, None, N_RAYS, MAX_RANGE)
        # mj_multiRay returns -1 for a miss; the robot's own body is excluded
        return np.where((dist < 0) | (dist > MAX_RANGE), float("inf"), dist)

    def step(self):
        v, w = self.cmd if time.time() - self.last_cmd < 1.0 else (0.0, 0.0)
        self.d.ctrl[0] = (v - w * HALF_TRACK) / WHEEL_R; self.d.ctrl[1] = (v + w * HALF_TRACK) / WHEEL_R
        for k, (mid, p0) in enumerate(self.movers):  # patrol with a triangle wave: mover 0 along y (right side of the room), mover 1 along x (top)
            half, v = (1.6, 0.25) if k == 0 else (2.0, 0.25)
            ph = (self.d.time * v) % (4 * half); off = (ph if ph < 2 * half else 4 * half - ph) - half
            self.d.mocap_pos[mid] = [p0[0] + (0.0 if k == 0 else off), p0[1] + (off if k == 0 else 0.0), p0[2]]
        mujoco.mj_step(self.m, self.d); self.n += 1
        t = self.d.time; stamp = rclpy.time.Time(seconds=int(t), nanoseconds=int((t % 1) * 1e9)).to_msg()
        if self.n % 5 == 0:  # 40 Hz
            self.clock_pub.publish(Clock(clock=stamp))
            x, y, yaw = self.pose(); q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
            tr = TransformStamped(); tr.header.stamp = stamp; tr.header.frame_id = "odom"; tr.child_frame_id = "base_link"
            tr.transform.translation.x, tr.transform.translation.y = x, y; tr.transform.rotation.z, tr.transform.rotation.w = q[2], q[3]
            self.tf.sendTransform(tr)
            od = Odometry(); od.header = tr.header; od.child_frame_id = "base_link"
            od.pose.pose.position.x, od.pose.pose.position.y = x, y; od.pose.pose.orientation.z, od.pose.pose.orientation.w = q[2], q[3]
            vel = np.zeros(6); mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.base, vel, 1)  # in the body frame
            od.twist.twist.linear.x, od.twist.twist.angular.z = float(vel[3]), float(vel[2]); self.odom_pub.publish(od)
        if self.n % 25 == 0:  # 8 Hz scan
            sc = LaserScan(); sc.header.stamp = stamp; sc.header.frame_id = "base_link"
            sc.angle_min, sc.angle_max, sc.angle_increment = -math.pi, math.pi - 2 * math.pi / N_RAYS, 2 * math.pi / N_RAYS
            sc.range_min, sc.range_max = 0.05, MAX_RANGE; sc.ranges = [float(r) for r in self.scan()]; self.scan_pub.publish(sc)
        if self.logf and self.n % 10 == 0:
            self.logf.write(f"{self.d.time:.3f}," + ",".join(f"{v:.5f}" for v in self.d.qpos) + "".join(f",{self.d.mocap_pos[mid][0]:.4f},{self.d.mocap_pos[mid][1]:.4f}" for mid, _ in self.movers) + "\n")
        if self.renderer and self.n % self.every == 0:
            self.renderer.update_scene(self.d, self.cam)
            from PIL import Image
            Image.fromarray(self.renderer.render()).save(os.path.join(self.frames, f"f_{self.saved:05d}.jpg"), quality=90); self.saved += 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="room.xml"); ap.add_argument("--frames", default=""); ap.add_argument("--every", type=int, default=10); ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--log", default="", help="write robot poses to this CSV for an offline replay"); ap.add_argument("--speed", type=float, default=1.0, help="real-time factor; 1 is real time"); a, _ = ap.parse_known_args()
    rclpy.init(); node = Bridge(a); t0 = time.time()
    try:
        while rclpy.ok():
            node.step(); rclpy.spin_once(node, timeout_sec=0.0)
            ahead = node.d.time / node.rate - (time.time() - t0)
            if ahead > 0.002: time.sleep(ahead)
    except KeyboardInterrupt:
        pass
    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
