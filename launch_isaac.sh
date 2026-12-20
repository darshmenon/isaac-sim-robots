#!/bin/bash
# Runs one script from scripts/ with the Isaac Sim python, one job at a time.
# Usage:  ./launch_isaac.sh SCRIPT.py [script arguments]        e.g.  ./launch_isaac.sh ur10_pick_place.py --out out
#   ISAAC_PY=/path/to/python   Isaac Sim python (default: python of the active venv)
#   HERO_LOOK=warehouse|room|studio|outdoor   world for scenes that use it
#   ROS=1                      also source ROS 2 Humble and set the settings Isaac's ROS 2 bridge needs
set -e
H=$(cd "$(dirname "$0")" && pwd); PY=${ISAAC_PY:-python}
[ -n "$1" ] || { echo "usage: $0 SCRIPT.py [args]"; exit 1; }
FREE=$(df --output=avail -m "$H" | tail -1); [ "$FREE" -gt 5000 ] || { echo "less than 5 GB free disk, stopping"; exit 1; }
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
if [ -n "$ROS" ]; then
  source /opt/ros/humble/setup.bash; export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  PKG=$($PY -c "import isaacsim, os; print(os.path.dirname(isaacsim.__file__))"); export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$PKG/exts/isaacsim.ros2.bridge/humble/lib
fi
S=$1; shift; cd "$H/scripts"
exec systemd-run --user --scope -p MemoryMax=6500M $PY "$S" "$@" 2>/dev/null || exec $PY "$S" "$@"
