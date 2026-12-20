#!/bin/bash
# starts move_group alone (no rviz, no controllers), plans the Panda sequence, saves JSON, stops move_group
OUT=${1:-$HOME/isaac_demos/moveit_plan/panda_plan2.json}; mkdir -p $(dirname $OUT)
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=78
python3 - <<'PY' > /tmp/claude-1000/s/999978504263/scratchpad/mg_launch2.py
print("""
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder
def generate_launch_description():
    c = MoveItConfigsBuilder("moveit_resources_panda").robot_description(file_path="config/panda.urdf.xacro").robot_description_semantic(file_path="config/panda.srdf").trajectory_execution(file_path="config/gripper_moveit_controllers.yaml").planning_pipelines(pipelines=["ompl"]).to_moveit_configs()
    return LaunchDescription([Node(package="moveit_ros_move_group", executable="move_group", output="screen", parameters=[c.to_dict()])])
""")
PY
ros2 launch /tmp/claude-1000/s/999978504263/scratchpad/mg_launch2.py > $(dirname $OUT)/move_group.log 2>&1 & MG=$!
sleep 15; python3 "$(dirname "$0")/plan_panda2.py" $OUT; RC=$?
kill $MG 2>/dev/null; sleep 1; pgrep -P $MG | xargs -r kill 2>/dev/null; exit $RC
