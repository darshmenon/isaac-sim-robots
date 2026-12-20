#!/bin/bash
# Stops only the processes started with ROS_DOMAIN_ID=77 (this demo), not other ROS 2 jobs.
for p in $(pgrep -f "tidybot_nav2|nav2_|lifecycle_manager|static_transform_publisher|map_server|ros2 "); do
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "ROS_DOMAIN_ID=77" && kill $p 2>/dev/null
done; sleep 2
