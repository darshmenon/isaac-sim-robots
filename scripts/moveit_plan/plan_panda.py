"""Plan a pick-and-place sequence for the Franka Panda with MoveIt 2 (OMPL) and save every joint trajectory to JSON.
No simulator and no rviz: move_group runs on its own with the Panda config; this script asks it for plans through the MoveGroup action.
Run:  source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=78; python3 plan_panda.py OUT.json  (start move_group first: ./run_plan.sh)"""
import sys, json, time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, PlanningOptions, RobotState
from sensor_msgs.msg import JointState
J = [f"panda_joint{i}" for i in range(1, 8)]
# joint-space goals (radians): ready, above the red cube, down, lifted, above the bin, down, lifted, ready.  Chosen to be reachable on a table in front of the robot.
GOALS = {"ready": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], "above_cube": [0.35, 0.35, 0.0, -2.0, 0.0, 2.35, 0.78], "grasp": [0.35, 0.65, 0.0, -2.0, 0.0, 2.6, 0.78],
         "lift": [0.35, 0.25, 0.0, -2.0, 0.0, 2.25, 0.78], "above_bin": [-0.55, 0.35, 0.0, -2.0, 0.0, 2.35, 0.78], "release": [-0.55, 0.6, 0.0, -2.0, 0.0, 2.55, 0.78]}
SEQ = ["ready", "above_cube", "grasp", "lift", "above_bin", "release", "above_bin", "ready"]
rclpy.init(); n = Node("plan_panda"); ac = ActionClient(n, MoveGroup, "move_action")
if not ac.wait_for_server(timeout_sec=60): sys.exit("move_group not found")
cur = {"names": J, "pos": GOALS["ready"]}; out = []
def plan(goal_name, start):
    req = MotionPlanRequest(); req.group_name = "panda_arm"; req.num_planning_attempts = 5; req.allowed_planning_time = 5.0; req.planner_id = "RRTConnectkConfigDefault"
    req.max_velocity_scaling_factor = 0.3; req.max_acceleration_scaling_factor = 0.3
    st = RobotState(); st.joint_state = JointState(name=J, position=start); req.start_state = st
    c = Constraints()
    for nme, v in zip(J, GOALS[goal_name]):
        jc = JointConstraint(); jc.joint_name = nme; jc.position = float(v); jc.tolerance_above = 0.001; jc.tolerance_below = 0.001; jc.weight = 1.0; c.joint_constraints.append(jc)
    req.goal_constraints.append(c)
    g = MoveGroup.Goal(); g.request = req; g.planning_options = PlanningOptions(); g.planning_options.plan_only = True
    f = ac.send_goal_async(g); rclpy.spin_until_future_complete(n, f); h = f.result(); r = h.get_result_async(); rclpy.spin_until_future_complete(n, r); res = r.result().result
    if res.error_code.val != 1: return None
    jt = res.planned_trajectory.joint_trajectory
    return {"goal": goal_name, "joint_names": list(jt.joint_names), "points": [{"t": p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, "q": list(p.positions)} for p in jt.points]}
pos = GOALS["ready"]
for gname in SEQ[1:]:
    t0 = time.time(); p = plan(gname, pos)
    if p is None: print("FAILED to plan", gname, flush=True); continue
    out.append(p); pos = p["points"][-1]["q"]; print("planned", gname, len(p["points"]), "points,", round(p["points"][-1]["t"], 2), "s, planning", round(time.time() - t0, 2), "s", flush=True)
json.dump({"planner": "MoveIt 2.5.10 OMPL RRTConnect, Franka Panda config", "segments": out}, open(sys.argv[1], "w"))
print("saved", sys.argv[1], len(out), "segments", flush=True); rclpy.shutdown()
