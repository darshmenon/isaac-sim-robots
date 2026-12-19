#!/bin/bash
# Nav2 drives a MuJoCo differential-drive robot through the Jetbot room to three goals. CPU only.  Usage: ./run_demo.sh OUTDIR [--frames]
# ROS_DOMAIN_ID is set to 77 so it does not mix with other ROS 2 jobs.
OUT=${1:-/home/asimov/isaac_demos/nav2_mujoco}; FR=${2:-}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $OUT; cd $OUT
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=77 MUJOCO_GL=osmesa
python3 $H/make_room.py --out $OUT ${DYNAMIC:+--dynamic} > /dev/null
pids=()
python3 $H/bridge.py --model $OUT/room.xml --speed ${SIM_SPEED:-1.0} ${FR:+--log $OUT/poses.csv} > $OUT/bridge.log 2>&1 & pids+=($!)
ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 map odom > $OUT/tf.log 2>&1 & pids+=($!)
ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$OUT/map.yaml -p use_sim_time:=true > $OUT/map_server.log 2>&1 & pids+=($!)
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=lifecycle_manager_map -p autostart:=true -p "node_names:=['map_server']" -p use_sim_time:=true > $OUT/lifecycle.log 2>&1 & pids+=($!)
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true autostart:=true use_composition:=False params_file:=$H/nav2_params.yaml > $OUT/nav2.log 2>&1 & pids+=($!)
timeout 1500 python3 $H/send_goals.py $OUT/goals_result.json > $OUT/goals.log 2>&1; rc=$?
for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; pkill -f "/opt/ros/humble/lib/(nav2_|lifecycle_manager)" 2>/dev/null
[ -n "$FR" ] && [ -f $OUT/poses.csv ] && python3 $H/replay_render.py --model $OUT/room.xml --poses $OUT/poses.csv --out $OUT
echo "run_demo finished rc=$rc"; cat $OUT/goals_result.json 2>/dev/null
