# Herbie

<!-- PHOTO: save one as media/herbie.jpg, then replace this comment with:
![Herbie, a ride-on car converted into a rover](media/herbie.jpg)
-->

Herbie is an outdoor rover built on a kids' ride-on car. It follows people and
drives paved paths using one depth camera, with all perception and control
running on board a Jetson Orin Nano.

This repo is the ROS 2 version: small Python nodes, custom messages, the
Arduino firmware, and a tool that turns field recordings into training data.
It replaces the single-script version in
[herbie-autonomy](https://github.com/ChandnaAmit/herbie-autonomy), which has
videos of the earlier version driving outdoors.

**Status:** work in progress. All nodes run on the robot, and the first field
run is done. See [Results so far](#results-so-far) for what works and what
doesn't yet.

## What it does

| Mode | Behavior |
| --- | --- |
| Manual | Driven with a PlayStation DualSense over Bluetooth |
| Person Follow | Follows the closest person and stops about 1 m away |
| Locked Follow | Stays with one tracked person |
| Autonomous | Finds the drivable path with a segmentation model and steers along it |

Herbie always starts in Idle. In the follow and Autonomous modes it stops for
obstacles ahead, and steers and backs away from obstacles on one side.

## How it works

```mermaid
flowchart LR
  cam["RealSense D435i<br/>color + aligned depth"] --> det["object_detector<br/>YOLO26m + ByteTrack"]
  cam --> path["path_planner<br/>segmentation + ribbon planner"]
  cam --> haz["hazard_monitor<br/>3 depth zones"]
  cam --> head["headlight_monitor"]
  joy["joy<br/>DualSense"] --> dc
  det --> dc["drive_controller<br/>modes, steering, throttle"]
  path --> dc
  haz --> dc
  dc -->|DriveCommand| br["arduino_bridge<br/>safety gate"]
  haz --> br
  head --> br
  br -->|USB serial| ard["Arduino Uno<br/>servo, motors, lights"]
```

- Only `drive_controller` publishes drive commands, and only `arduino_bridge`
  opens the serial port.
- The algorithms live in `herbie_core`, plain Python with no ROS imports, so
  they can be tested on any computer.
- `hud_recorder` draws a live overlay. Each run records compressed color and
  depth plus Herbie's topics to an MCAP bag for replay.

### Safety layers

1. **Physical switch:** cuts power to the motors.
2. **Firmware timeout:** the motors stop 500 ms after the last motor command.
3. **Safety gate in `arduino_bridge`:** blocks forward motion for an obstacle
   ahead, and all motion when hazard data is over 300 ms old. It is off in
   Manual, where the driver has full control.
4. **Controller link check:** in Manual, the motors stop when the controller's
   Bluetooth reports stop for 0.3 s.

This is a hobby R&D project, not a certified safety system. Test with the
wheels off the ground first, and keep the power switch within reach.

## Hardware

| Part | Used for |
| --- | --- |
| Jetson Orin Nano Super 8 GB | All perception and control |
| Intel RealSense D435i | Color and depth |
| Arduino Uno | Steering servo, motor and headlight signals |
| Cytron MDD10A | Motor driver |
| PlayStation DualSense | Manual driving, mode buttons, stop |

Software: JetPack 7.2.2, Ubuntu 24.04, ROS 2 Jazzy with `rmw_zenoh`,
Ultralytics 8.4 and TensorRT 10.16. The robot's desktop is Corebrum OS; the
top-bar and launcher scripts in `scripts/` are specific to it.

## Results so far

| Check | Result |
| --- | --- |
| Detector rate on the robot | About 27 Hz with nobody in view, 13 Hz while following |
| Hazard-data stops while following | About 33 a minute in field run 1, about 8 a minute on the bench after fixes, then none in the next bench run with the 300 ms limit |
| Person Follow, two people | Picked the closer person both times they swapped distance |
| Locked Follow, two people crossing at 0.6-2 m | Can switch to the wrong person when the tracker changes IDs |
| Path model on its original validation set (summer) | 96.8% of frames gave a usable path |
| Path model on a dark winter trail | 19.5% of frames gave a usable path |

The two main problems being worked on are Locked Follow when people cross, and
retraining the path model with winter frames.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/herbie_core` | Planner, follow logic, hazards, safety gate, HUD drawing, tests |
| `src/herbie_nodes` | ROS 2 nodes, launch files, configuration, URDF |
| `src/herbie_interfaces` | Custom messages and services |
| `firmware/` | Arduino sketch and upload script |
| `tools/autonomy_herbie_data` | Field recordings to training data and model scorecards |
| `scripts/` | Field-run launcher and desktop buttons |
| `models/` | `herbie_seg.pt`, the drivable-path segmentation model |

## Try the core without a robot

Needs Python 3.10 to 3.12.

```bash
git clone https://github.com/ChandnaAmit/herbie-ros2.git
cd herbie-ros2/src/herbie_core
python -m venv .venv && source .venv/bin/activate
pip install "numpy==1.26.4" "opencv-python-headless<4.12" pytest
PYTHONPATH=. python -m pytest
```

## Run it on a robot

This is an outline from one robot, not a turnkey installer.

1. Install ROS 2 Jazzy and the packages listed in
   [`src/herbie_nodes/package.xml`](src/herbie_nodes/package.xml).
2. Clone this repo to `~/herbie_ws`. Create a Python environment with
   `--system-site-packages`, PyTorch and Ultralytics. Keep NumPy at 1.26.4;
   NumPy 2 breaks `cv_bridge`.
3. Create `~/herbie_setup/env.sh`, which the scripts source:

   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/venvs/herbie/bin/activate      # your Python environment
   if [ -f ~/herbie_ws/install/setup.bash ]; then source ~/herbie_ws/install/setup.bash; fi
   ```

4. Build the TensorRT engines on the robot; they only run on the GPU and
   TensorRT version they were built with. The path model is in `models/`, and
   Ultralytics downloads `yolo26m.pt`:

   ```bash
   mkdir -p ~/herbie_models/engines && cd ~/herbie_models/engines
   cp ~/herbie_ws/models/herbie_seg.pt .
   yolo export model=herbie_seg.pt format=engine quantize=16 device=0 workspace=2
   yolo export model=yolo26m.pt format=engine imgsz=640 quantize=16 device=0 workspace=2
   ```

   To use engines from elsewhere, set the `detector_engine` and `seg_engine`
   launch arguments.
5. Install the ServoTimer2 library, then flash the Arduino with
   `firmware/upload.sh`.
6. Measure your own steering center and limits. Set them in
   `src/herbie_nodes/config/steering.yaml` and in the firmware.

```bash
cd ~/herbie_ws
python -m colcon build --symlink-install
source ~/herbie_setup/env.sh

# Camera and all nodes, but no serial port: the motors cannot move
ros2 launch herbie_nodes herbie_field.launch.py dry_run:=true

# Live: this can move the motors
ros2 launch herbie_nodes herbie_field.launch.py
```

### Controls

| Input | Action |
| --- | --- |
| Left stick / right stick | Throttle / steering (Manual) |
| Cross, Square, Triangle, Circle | Manual, Autonomous, Person Follow, Locked Follow |
| L1 | Live overlay on or off |
| R1 | Mark this moment in the recording |
| L2 + R2 for 1 s | Stop and close the recording |

## Notes on the code

Labels such as M3 or M5 in comments and launch file names are build milestones.
"test10.py" is the earlier single-script version.

Herbie was built with help from Claude Code.

## License

[AGPL-3.0](LICENSE). Herbie uses
[Ultralytics](https://github.com/ultralytics/ultralytics), which is also
AGPL-3.0.
