# isaac-sim-robots

Robot simulations in NVIDIA Isaac Sim 4.5 and Isaac Lab 2.1, run headless on one laptop (RTX 3500 Ada 12 GB, 15 GB RAM, pip install, Python 3.10): a UR10 arm doing pick and place, and legged robots trained with PPO. Each script writes an MP4 and a GIF.

## Results

| Robot | What | Result |
|---|---|---|
| UR10 arm | Suction pick and place of a cube (`scripts/ur10_pick_place.py`) | Cube lands within 1 mm of the target |
| UR10 arm | Picks four coloured cubes one after another into their own slots (`scripts/ur10_pick_by_color.py`) | All four land with 0.000 m error |
| ANYmal-D quadruped | Flat-ground velocity tracking, PPO, 2048 envs, 250 iterations (about 6 minutes) | Mean reward -0.73 to 11.74 |
| Unitree Go2 quadruped | Flat ground, PPO, 2048 envs, 300 iterations (about 4 minutes) | Mean reward -0.54 to 29.0 |
| Boston Dynamics Spot | Flat ground, PPO, 2048 envs, 300 iterations (about 14 minutes) | Mean reward to 217.6 |
| Unitree H1 humanoid | Flat ground, PPO, 2048 envs, 400 iterations (about 20 minutes) | Mean reward -0.18 to 29.4 |

![UR10 pick and place](docs/ur10_pick_place.gif)
![UR10 colour pick](docs/ur10_pick_by_color.gif)
![ANYmal-D walking](docs/anymal_d_walk.gif)
![Go2 walking](docs/go2_flat_walk.gif)
![Spot walking](docs/spot_flat_walk.gif)
![H1 walking](docs/h1_flat_walk.gif)

Still to record: Go2 rough terrain, Cassie, UR10 reach, Franka lift and drawer, Shadow hand, Unitree G1 (the first G1 run was stopped too early; it needs about 1500 iterations).

## Setup that worked
```bash
python3 -m venv env && . env/bin/activate
pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118   # Isaac Lab 2.1 wants torch 2.5.1
pip install "setuptools<70" wheel toml "numpy==1.26.4"; pip install --no-build-isolation flatdict==4.0.1
git clone --branch v2.1.0 https://github.com/isaac-sim/IsaacLab.git && ./IsaacLab/isaaclab.sh --install rsl_rl
```

## Problems met and fixes
- **Startup hangs forever** after "app ready": use `SimulationApp({"headless": True, "create_new_stage": False})`. The default waits for a viewport frame that never comes.
- **Isaac Lab core package fails to build**: `flatdict` needs `pkg_resources` (old setuptools, `--no-build-isolation`) and the core package needs `toml`. Also keep numpy below 2.
- **The newest torch does not match Isaac Lab 2.1**: use torch 2.5.1 (cu118).
- **UR10 suction never grips**: `end_effector_offset` is the height of the cup above the cube centre. 0.20 m leaves the cup 0.2 m up; 0.025 m works.
- **Memory**: one Isaac job needs about 7 GB RAM and the first camera run compiles shaders for several minutes. Run jobs one at a time as capped services: `systemd-run --user -p MemoryMax=6500M ...`.

## Scripts
- `scripts/ur10_pick_place.py`: UR10 + Isaac's `PickPlaceController`, records MP4 and GIF.
- `scripts/ur10_pick_by_color.py`: UR10 picks four coloured cubes in turn, records MP4 and GIF.
- `scripts/train_play_record.sh`: train any Isaac Lab rsl_rl task, play it back, write MP4 and GIF.

## Roadmap
Link Isaac to ROS 2 (UR3 MoveIt pick and place, quadruped Nav2) through Isaac's ROS 2 bridge; more robots from the list above.
