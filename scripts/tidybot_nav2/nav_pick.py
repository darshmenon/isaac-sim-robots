"""Sends Nav2 to a pre-grasp pose in front of the table, then tells the bridge to run the arm pick and place. Writes result.json. Run after the bridge and Nav2 are up."""
import json, math, sys, time
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
out = sys.argv[1] if len(sys.argv) > 1 else "result.json"; GOAL = (0.38, 0.0, 0.0)
rclpy.init(); nav = BasicNavigator(); status = []
nav.create_subscription(String, "/arm_status", lambda m: status.append(json.loads(m.data)), 10); pub = nav.create_publisher(String, "/arm_cmd", 10)
t_disc = time.time()
while time.time() - t_disc < 6: rclpy.spin_once(nav, timeout_sec=0.2)  # let DDS discovery finish, otherwise the first get_state reply can be lost and the wait never ends
nav.waitUntilNav2Active(navigator="bt_navigator", localizer="bt_navigator")
g = PoseStamped(); g.header.frame_id = "map"; g.header.stamp = nav.get_clock().now().to_msg(); g.pose.position.x, g.pose.position.y = GOAL[0], GOAL[1]
g.pose.orientation.z, g.pose.orientation.w = math.sin(GOAL[2] / 2), math.cos(GOAL[2] / 2)
t0 = nav.get_clock().now().nanoseconds / 1e9; nav.goToPose(g)
while not nav.isTaskComplete(): time.sleep(0.5)
r = nav.getResult(); dt = nav.get_clock().now().nanoseconds / 1e9 - t0
res = {"nav": {TaskResult.SUCCEEDED: "reached", TaskResult.CANCELED: "cancelled", TaskResult.FAILED: "failed"}.get(r, str(r)), "nav_sim_seconds": round(dt, 1)}; print(res, flush=True)
if r == TaskResult.SUCCEEDED:
    time.sleep(1.5); pub.publish(String(data="pick_place")); t1 = time.time()
    while not status and time.time() - t1 < 120: rclpy.spin_once(nav, timeout_sec=0.2)  # the bridge answers when the arm sequence ends
    res["arm"] = status[0] if status else "no answer"
json.dump(res, open(out, "w"), indent=1); print("RESULT", res, flush=True); nav.destroy_node(); rclpy.shutdown()
