#!/bin/bash
# Nav2 drives the TidyBot base to a pre-grasp pose in front of the table, then the arm picks the cube and places it with inverse kinematics. CPU only.
# Usage: ./run_demo.sh OUTDIR     ROS_DOMAIN_ID is 77 so it does not mix with other ROS 2 jobs.
OUT=${1:-/home/asimov/isaac_demos/tidybot_nav2}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $OUT; cd $OUT
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=77 MUJOCO_GL=osmesa
python3 $H/make_map.py --out $OUT > /dev/null
pids=()
python3 $H/bridge_tidybot.py --log $OUT/poses.csv > $OUT/bridge.log 2>&1 & pids+=($!)
ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 map odom > $OUT/tf.log 2>&1 & pids+=($!)
ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$OUT/map.yaml -p use_sim_time:=true > $OUT/map_server.log 2>&1 & pids+=($!)
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=lifecycle_manager_map -p autostart:=true -p "node_names:=['map_server']" -p use_sim_time:=true > $OUT/lifecycle.log 2>&1 & pids+=($!)
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true autostart:=true use_composition:=False params_file:=$H/nav2_params.yaml > $OUT/nav2.log 2>&1 & pids+=($!)
for i in $(seq 1 90); do grep -q "Managed nodes are active" $OUT/nav2.log 2>/dev/null && break; sleep 1; done; sleep 3  # start the goal script only when Nav2 is up, a request sent earlier gets lost
timeout 600 python3 $H/nav_pick.py $OUT/result.json > $OUT/nav_pick.log 2>&1; rc=$?
for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; $H/stop77.sh
echo "run_demo finished rc=$rc"; cat $OUT/result.json 2>/dev/null
