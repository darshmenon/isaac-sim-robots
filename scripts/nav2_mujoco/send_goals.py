"""Sends the three room goals to Nav2 one after another and writes goals_result.json. Run after Nav2 is up (ROS 2 Humble sourced)."""
import json, math, sys, time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

GOALS = [(3.2, -3.2), (3.2, 3.2), (-3.2, 3.2)]
out = sys.argv[1] if len(sys.argv) > 1 else "goals_result.json"
rclpy.init(); nav = BasicNavigator()
nav.waitUntilNav2Active(navigator="bt_navigator", localizer="bt_navigator")
res = []
for i, (x, y) in enumerate(GOALS):
    g = PoseStamped(); g.header.frame_id = "map"; g.header.stamp = nav.get_clock().now().to_msg(); g.pose.position.x, g.pose.position.y = x, y; g.pose.orientation.w = 1.0
    t0 = nav.get_clock().now().nanoseconds / 1e9; nav.goToPose(g)
    while not nav.isTaskComplete(): time.sleep(0.5)
    r = nav.getResult(); dt = nav.get_clock().now().nanoseconds / 1e9 - t0
    res.append({"goal": i, "xy": [x, y], "result": {TaskResult.SUCCEEDED: "reached", TaskResult.CANCELED: "cancelled", TaskResult.FAILED: "failed"}.get(r, str(r)), "sim_seconds": round(dt, 1)})
    print("GOAL", res[-1], flush=True)
json.dump(res, open(out, "w"), indent=1); print("GOALS_DONE", flush=True)
nav.destroy_node(); rclpy.shutdown()
