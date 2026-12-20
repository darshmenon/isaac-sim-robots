"""MoveIt 2 planning for the Panda with collision objects, Cartesian paths and an attached object.
Planning scene: table top, a bin pad, a post (obstacle) and the cube. Sequence: ready -> above the cube (joint space, collision checked) -> straight-line Cartesian descent ->
attach the cube to the hand -> Cartesian lift -> joint-space move over the bin around the post -> Cartesian descent -> detach -> Cartesian retreat -> ready.
Saves every segment, whether MoveIt solved it, and the fraction of each Cartesian path it achieved, to JSON.
python3 plan_panda2.py OUT.json   (move_group must be running: run_plan2.sh)"""
import sys, json, time, math, os
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, PlanningOptions, RobotState, CollisionObject, AttachedCollisionObject, PlanningScene
from moveit_msgs.srv import GetCartesianPath, GetPositionFK, ApplyPlanningScene
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
J = [f"panda_joint{i}" for i in range(1, 8)]; READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
ABOVE_CUBE = [0.35, 0.35, 0.0, -2.0, 0.0, 2.35, 0.78]; ABOVE_BIN = [-0.55, 0.35, 0.0, -2.0, 0.0, 2.35, 0.78]
rclpy.init(); n = Node("plan_panda2"); ac = ActionClient(n, MoveGroup, "move_action")
cart = n.create_client(GetCartesianPath, "compute_cartesian_path"); fk = n.create_client(GetPositionFK, "compute_fk"); aps = n.create_client(ApplyPlanningScene, "apply_planning_scene")
for c in (cart, fk, aps): c.wait_for_service(timeout_sec=60)
if not ac.wait_for_server(timeout_sec=60): sys.exit("move_group not found")
def box(name, size, xyz):
    o = CollisionObject(); o.header = Header(frame_id="panda_link0"); o.id = name; p = SolidPrimitive(); p.type = SolidPrimitive.BOX; p.dimensions = list(size); o.primitives.append(p)
    ps = Pose(); ps.position.x, ps.position.y, ps.position.z = xyz; ps.orientation.w = 1.0; o.primitive_poses.append(ps); o.operation = CollisionObject.ADD; return o
def state(q): st = RobotState(); st.joint_state = JointState(name=J + ["panda_finger_joint1", "panda_finger_joint2"], position=list(map(float, q)) + [0.04, 0.04]); st.is_diff = False; return st
def fk_pose(q):
    r = GetPositionFK.Request(); r.header = Header(frame_id="panda_link0"); r.fk_link_names = ["panda_hand"]; r.robot_state = state(q)
    f = fk.call_async(r); rclpy.spin_until_future_complete(n, f); return f.result().pose_stamped[0].pose
# --- planning scene: table (robot base is on the table top, so the slab is just below the base), cube, post that must be avoided
CUBE_XY = None
hand0 = fk_pose(ABOVE_CUBE); cx, cy = hand0.position.x, hand0.position.y; hz = hand0.position.z
objs = [box("table", (1.5, 1.1, 0.04), (0.3, 0.0, -0.025)), box("cube", (0.05, 0.05, 0.05), (cx, cy, hz - 0.10 - 0.12 - 0.0)), box("post", (0.08, 0.08, 0.35), (-0.10, 0.45, 0.17))]
objs = [o for o in objs if o.id not in os.environ.get("SKIP","").split(",")]
req = ApplyPlanningScene.Request(); req.scene = PlanningScene(); req.scene.is_diff = True; req.scene.world.collision_objects = objs
f = aps.call_async(req); rclpy.spin_until_future_complete(n, f); print("planning scene applied:", f.result().success, "objects:", [o.id for o in objs], flush=True)
def joint_plan(goal_q, start_q, label, attach=None):
    r = MotionPlanRequest(); r.group_name = "panda_arm"; r.num_planning_attempts = 8; r.allowed_planning_time = 8.0; r.planner_id = "RRTConnectkConfigDefault"; r.max_velocity_scaling_factor = 0.3; r.max_acceleration_scaling_factor = 0.3; r.start_state = state(start_q)
    if attach: r.start_state.attached_collision_objects.append(attach)
    c = Constraints()
    for nme, v in zip(J, goal_q):
        jc = JointConstraint(); jc.joint_name = nme; jc.position = float(v); jc.tolerance_above = 0.001; jc.tolerance_below = 0.001; jc.weight = 1.0; c.joint_constraints.append(jc)
    r.goal_constraints.append(c); g = MoveGroup.Goal(); g.request = r; g.planning_options = PlanningOptions(); g.planning_options.plan_only = True
    fu = ac.send_goal_async(g); rclpy.spin_until_future_complete(n, fu); h = fu.result(); ru = h.get_result_async(); rclpy.spin_until_future_complete(n, ru); res = ru.result().result
    ok = res.error_code.val == 1; jt = res.planned_trajectory.joint_trajectory
    return {"goal": label, "type": "joint_space_collision_checked", "solved": ok, "joint_names": list(jt.joint_names), "points": [{"t": p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, "q": list(p.positions)} for p in jt.points]}
def cartesian(start_q, dz, label, attach=None):
    p0 = fk_pose(start_q); p1 = Pose(); p1.position.x, p1.position.y, p1.position.z = p0.position.x, p0.position.y, p0.position.z + dz; p1.orientation = p0.orientation
    r = GetCartesianPath.Request(); r.header = Header(frame_id="world"); r.start_state = state(start_q); r.group_name = "panda_arm"; r.link_name = "panda_hand"; r.waypoints = [p1]; r.max_step = 0.01; r.jump_threshold = 0.0; r.avoid_collisions = AVOID
    if attach: r.start_state.attached_collision_objects.append(attach)
    fu = cart.call_async(r); rclpy.spin_until_future_complete(n, fu); res = fu.result(); jt = res.solution.joint_trajectory; print("  cart error_code", res.error_code.val, "fraction", res.fraction, flush=True)
    pts = [{"t": p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, "q": list(p.positions)} for p in jt.points]
    # MoveIt returns no timing for Cartesian paths: give a constant speed of 0.08 m/s
    L = abs(dz); T = max(1.0, L / 0.08)
    for i, p in enumerate(pts): p["t"] = T * i / max(1, len(pts) - 1)
    return {"goal": label, "type": "cartesian_straight_line", "solved": res.fraction > 0.99, "fraction": float(res.fraction), "length_m": L, "joint_names": list(jt.joint_names), "points": pts}
import os
AVOID = os.environ.get("AVOID","1")=="1"
print("hand at above_cube", hand0.position.x, hand0.position.y, hand0.position.z, "quat", hand0.orientation.x, hand0.orientation.y, hand0.orientation.z, hand0.orientation.w, flush=True)
def scene_diff(add=None, remove=None):
    r = ApplyPlanningScene.Request(); r.scene = PlanningScene(); r.scene.is_diff = True
    if remove:
        o = CollisionObject(); o.id = remove; o.operation = CollisionObject.REMOVE; o.header = Header(frame_id="panda_link0"); r.scene.world.collision_objects.append(o)
    if add: r.scene.world.collision_objects.append(add)
    f = aps.call_async(r); rclpy.spin_until_future_complete(n, f); return f.result().success
segs = []; q = READY
def add(s):
    global q
    segs.append(s); print(s["goal"], s["type"], "solved" if s["solved"] else "FAILED", "fraction", s.get("fraction", "-"), len(s["points"]), "pts", flush=True)
    if s["solved"] and s["points"]: q = s["points"][-1]["q"]
add(joint_plan(ABOVE_CUBE, q, "above_cube"))
add(cartesian(q, -0.12, "descend_to_cube"))
att = AttachedCollisionObject(); att.link_name = "panda_hand"; att.object = box("cube", (0.05, 0.05, 0.05), (0.0, 0.0, 0.10)); att.object.header.frame_id = "panda_hand"; att.touch_links = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
print("remove world cube:", scene_diff(remove="cube"), flush=True); segs.append({"goal": "attach_cube", "type": "event", "solved": True, "points": []}); print("attach_cube event", flush=True)
add(cartesian(q, 0.15, "lift_with_cube", attach=att))
add(joint_plan(ABOVE_BIN, q, "move_over_bin_around_post", attach=att))
add(cartesian(q, -0.12, "descend_to_bin", attach=att))
hp = fk_pose(q); print("re-add cube at bin:", scene_diff(add=box("cube", (0.05, 0.05, 0.05), (hp.position.x, hp.position.y, hp.position.z - 0.10))), flush=True); segs.append({"goal": "detach_cube", "type": "event", "solved": True, "points": []}); print("detach_cube event", flush=True)
add(cartesian(q, 0.15, "retreat"))
add(joint_plan(READY, q, "ready"))
json.dump({"planner": "MoveIt 2.5.10: OMPL RRTConnect + Cartesian path service, Franka Panda config, collision objects table/cube/post", "scene": [o.id for o in objs], "segments": segs}, open(sys.argv[1], "w"))
print("saved", sys.argv[1], "solved", sum(1 for s in segs if s["solved"]), "of", len(segs), flush=True); rclpy.shutdown()
