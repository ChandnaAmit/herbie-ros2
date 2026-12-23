# Herbie: an outdoor rover on ROS 2

<img width="968" alt="Herbie, a white ride-on car converted into an autonomous rover" src="https://github.com/user-attachments/assets/cd7cc3ad-1d50-4efa-9b65-72a3647de033" />

Herbie is a kids' ride-on car that I turned into an outdoor robot. It follows
people, drives paved paths and stops for obstacles using one depth camera. All
perception and control run on board, on an NVIDIA Jetson Orin Nano Super.

It is a hobby project that I use to learn robotics on real hardware, outdoors.
This repo is the ROS 2 version. It replaces the single-script version in
[herbie-autonomy](https://github.com/ChandnaAmit/herbie-autonomy).

**Status on December 22, 2026:** M0 to M4 are done. M5 (field-ready robot) and
M6 (recording and remote view) are in progress. The first outdoor run on ROS 2
was on December 19. See [Milestones](#milestones) and
[Results so far](#results-so-far).

**Contents:**
[Videos](#videos) ·
[Driving modes](#driving-modes) ·
[Milestones](#milestones) ·
[Results](#results-so-far) ·
[Hardware](#hardware) ·
[Software](#software) ·
[How it works](#how-it-works) ·
[Safety](#safety) ·
[Data loop](#from-field-run-to-better-model) ·
[Setup](#run-it-on-a-robot) ·
[License](#license)

## Videos

These show the earlier single-script version driving outdoors. The follow logic
and path planner in this repo were ported from it.

- [Autonomous mode, outdoor test](https://youtu.be/tP_Axe6zLL8)
- [Person following, outdoor test](https://youtu.be/ONJ6ncm3Dvs)

## Driving modes

| Mode | What Herbie does |
| --- | --- |
| Idle | Motors off, steering centered. Herbie always starts here. |
| Manual | I drive with a PlayStation DualSense controller. |
| Person Follow | Follows the closest person and stops about 1 m away. |
| Locked Follow | Picks one person and tries to stay with them when others are around. |
| Autonomous | Finds the drivable path with a segmentation model and steers along it. |

One button on the controller switches modes at any time, so I can take over
without touching the car.

In the follow and Autonomous modes, Herbie waits for an obstacle ahead to clear.
For an obstacle on one side, it steers toward that side and backs up, which
swings the nose away. After three failed tries it stops and waits for me.

## Milestones

✅ Done: 5 · 🟡 In progress: 2 · ⚪ Planned: 11

### Build the robot

| | Milestone | What it adds |
| --- | --- | --- |
| ✅ | **M0** Workspace and replay | ROS 2 workspace, the original algorithms moved into a tested Python library, and old videos replayed frame by frame |
| ✅ | **M1** Path planner | Path segmentation, the ribbon planner and one node that makes every driving decision, checked against recordings of the old script |
| ✅ | **M2** Detection and follow | YOLO26m with ByteTrack, Person Follow and Locked Follow |
| ✅ | **M3** Depth and hazards | RealSense color and depth, distance to each person, three hazard zones and side recovery |
| ✅ | **M4** Firmware, bridge and controller | 500 ms motor timeout, safety gate, measured steering limits and DualSense driving |
| 🟡 | **M5** Field-ready robot | One-touch start, automatic recording, run reports and field testing |
| 🟡 | **M6** Recording and remote view | Foxglove live view, face blur after a run, an activity log and alerts |

**Where M5 stands**

- [x] Start from the 7-inch screen and drive with only the controller
- [x] Record every run and build a report from it
- [x] First outdoor run on ROS 2, 11.7 minutes with every mode used
- [x] Data tool that turns a run into training frames and a model score
- [ ] Path model that handles dark winter pavement
- [ ] Locked Follow that stays on the right person when two people cross
- [ ] Fork picker, so Herbie can choose left, straight or right
- [ ] Next field run to confirm the fixes

**Where M6 stands**

- [x] Foxglove bridge starts with the field launch when it is installed
- [ ] Face blur on the videos and training images made after a run
- [ ] Activity log: one row a second, plus every stop and mode change
- [ ] Alerts when Herbie sees a bad pattern, such as repeated back-ups

### Sense and explain

| | Milestone | What it adds | Done when |
| --- | --- | --- | --- |
| ⚪ | **M7** AI agent, read-only first | An agent connected through Corebrum Synapse reads Herbie's status and explains what it did | Stopping the agent mid-drive changes nothing about the driving |
| ⚪ | **M8** Wheel encoders | Optical encoders on the rear wheels, publishing `/odom` | Distance error is measured on a 10 m straight and a loop, and a stuck wheel is detected |
| ⚪ | **M9** Rear camera and Guide mode | Rear view, clearance while backing up, and a mode where Herbie leads me | Clearance is within 15 cm of a tape measure, and Herbie leads at 3 to 5 ft and stops when I stop |
| ⚪ | **M10** Object search | "Find a cat" while driving | It gives the right direction without losing the person it is following |
| ⚪ | **M11** Night mission | Headlights controlled by camera exposure | The lights switch correctly at dusk on three runs |

### Talk, navigate and learn

| | Milestone | What it adds | Done when |
| --- | --- | --- | --- |
| ⚪ | **M12** Voice | "Follow me", "stop", "why did you stop?" and "make a U-turn" | Spoken commands work outdoors over a phone hotspot |
| ⚪ | **M13** Agent drive mode | Capped driving through the standard `/cmd_vel` topic, off by default | The agent drives Herbie around a box after it gets stuck |
| ⚪ | **M14** IMU and rear check | Stuck, bump and tilt detection, and a check for people behind | Herbie stops backing up when a person is behind it |
| ⚪ | **M15** Localization | RTK GPS or visual SLAM, combined with wheel odometry and the IMU | Two drives of the same loop line up on a map |
| ⚪ | **M16** Return home | "Herbie, come home" | It returns to within 1 m of the start from 30 m away, three times in a row |
| ⚪ | **M17** Learned driving | A ResNet18 model trained on my own driving | It matches my steering in a silent trial, then drives a loop |

I also plan to package some of these features as reusable skills for other
robots running Corebrum Synapse.

## Results so far

| Check | Result |
| --- | --- |
| Detector rate on the robot | About 27 Hz with nobody in view, 13 Hz while following |
| Stops caused by late hazard data while following | About 33 a minute in field run 1. After fixes, about 8 a minute on the bench, then none in the next bench run with a 300 ms limit |
| Person Follow with two people | Picked the closer person both times they swapped distance |
| Locked Follow with two people crossing at 0.6 to 2 m | Can switch to the wrong person when the tracker changes IDs |
| Path model on its original summer validation set | 96.8% of frames gave a usable path |
| Path model on a dark winter trail | 19.5% of frames gave a usable path |

**What the first field run taught me.** Following was jerky. The recordings
showed the cause: the CPU was full, so depth frames arrived late, and the safety
gate cut the motors 170 times. Autonomous mode struggled because the path model
missed dark asphalt under an overcast winter sky. I could study both problems at
home by replaying the run.

## Hardware

### On the robot

| Part | Used for |
| --- | --- |
| Kids' ride-on car, about 42 in long and 24 in wide, 26.5 in wheelbase | Chassis |
| NVIDIA Jetson Orin Nano Super Developer Kit, 8 GB | All perception, planning and control |
| 256 GB NVMe SSD | Operating system, code and run recordings |
| 256 GB microSD card | Backup and media |
| Intel RealSense D435i | Color and depth. Its IMU is not in use yet (M14) |
| Arduino Uno, powered over USB | Steering, motor and headlight signals |
| Cytron MDD10A dual motor driver | Power to the two drive motors |
| Two brushed 12 V 550 motors with gearboxes | Rear-wheel drive, one motor per side |
| Steering servo | Front-wheel steering |
| COB LED headlights with a Mean Well LDH-45 driver | Dimmable headlights |
| 12 V LiFePO4 battery | Drive motors, steering servo and headlights |
| DeWalt 20 V battery | Jetson |
| Physical power switch with a red LED | Cuts power to the motor driver and headlights |
| 7-inch screen | Start button and live overlay |
| PlayStation DualSense controller, over Bluetooth | Manual driving, mode changes and stop |

### Being added

| Part | Used for | Milestone |
| --- | --- | --- |
| Two Pololu QTRX-MD-02A reflectance sensors with 3D printed encoder disks | Wheel speed, direction and distance | M8 |
| Logitech C920 webcam | Rear view | M9 |

### Off the robot

A desktop PC with an NVIDIA RTX 2070 (8 GB) trains the models.

### Wiring

```mermaid
flowchart TD
  cam["RealSense D435i"] -->|USB| jet["Jetson Orin Nano Super"]
  pad["DualSense"] -->|Bluetooth| jet
  jet --> scr["7-inch screen"]
  jet -->|USB serial and power| ard["Arduino Uno"]
  dew["DeWalt 20 V battery"] ==> jet
  bat["12 V LiFePO4 battery"] ==> sw["Power switch<br/>red LED"]
  bat ==> servo
  ard -->|D4| servo["Steering servo"]
  ard -->|"D7 to D10"| drv["Cytron MDD10A"]
  ard -->|D6| led["Mean Well LDH-45"]
  sw ==> drv
  sw ==> led
  drv ==> mot["Two rear motors"]
  led ==> lamp["COB headlights"]
```

| Arduino pin | Signal |
| --- | --- |
| D4 | Steering servo |
| D6 | Headlight brightness (PWM) |
| D7, D8 | Left and right motor direction |
| D9, D10 | Left and right motor power (10 kHz PWM) |

In the diagram, thick lines are battery power. Thin lines are signals and USB.
The Jetson has its own battery, so it stays on when the power switch cuts the
motors.

## Software

| Layer | What I use |
| --- | --- |
| System | Ubuntu 24.04, JetPack 7.2.2, Corebrum OS |
| Robot framework | ROS 2 Jazzy with `rmw_zenoh` |
| People detection | YOLO26m with ByteTrack |
| Path detection | Custom YOLO26s segmentation model |
| Model runtime | Ultralytics 8.4, TensorRT 10.16 (FP16) |
| Recording and viewing | rosbag2 (MCAP), Foxglove |
| Languages | Python for the nodes, C++ for the firmware |

## How it works

```mermaid
flowchart TD
  cam["realsense2_camera<br/>color and aligned depth"]
  det["object_detector<br/>YOLO26m and ByteTrack"]
  path["path_planner<br/>segmentation and ribbon planner"]
  haz["hazard_monitor<br/>left, center and right zones"]
  head["headlight_monitor<br/>sky and ground brightness"]
  joy["joy<br/>DualSense"]
  dc["drive_controller<br/>modes, steering, throttle, recovery"]
  br["arduino_bridge<br/>safety gate"]
  ard["Arduino Uno<br/>servo, motors, lights, 500 ms timeout"]
  cam --> det
  cam --> path
  cam --> haz
  cam --> head
  det -->|"/herbie/detections"| dc
  path -->|"/herbie/path"| dc
  haz -->|"/herbie/hazards"| dc
  joy -->|"/joy"| dc
  dc -->|"/herbie/drive_cmd"| br
  haz -->|"/herbie/hazards"| br
  head -->|"/herbie/headlights"| br
  br -->|USB serial| ard
  style dc stroke-width:3px
  style br stroke-width:3px
```

- **One node decides.** Only `drive_controller` publishes drive commands.
- **One node talks to the motors.** Only `arduino_bridge` opens the serial port.
- **The algorithms are plain Python.** They live in `herbie_core` with no ROS
  imports, so they can be tested on any computer.
- **Everything is recorded.** Each field run saves compressed color and depth
  plus Herbie's topics. `hud_recorder` draws the live overlay, and the same
  overlay can be made into a video after the run.

### Ribbon planner

The camera sits about 13 inches off the ground, so Herbie plans only the short
stretch of path it can see.

1. The segmentation model marks the drivable area in the image.
2. The planner lays 11 curved, car-width ribbons over it, from left to right.
3. Each ribbon has 8 bands. A band passes when at least 90% of it is drivable.
4. The best ribbon sets the steering. More passing bands allow more speed.
5. Herbie needs at least 2 passing bands. It rides through a short dropout, then
   stops if the path does not come back.

## Safety

1. **Physical switch:** cuts power to the motors.
2. **Firmware timeout:** the Arduino stops the motors 500 ms after the last motor
   command.
3. **Safety gate:** `arduino_bridge` blocks forward motion when an obstacle is
   ahead, and all motion when hazard data is more than 300 ms old.
4. **Controller link check:** in Manual, the motors stop when the controller's
   Bluetooth reports stop for 0.3 s.

The safety gate is off in Manual, where the driver has full control.

> [!WARNING]
> This is a hobby R&D project, not a certified safety system. Test with the
> wheels off the ground first and keep the power switch within reach.

## From field run to better model

```mermaid
flowchart LR
  run["Field run"] --> score["Score the<br/>current model"]
  score --> pick["Pick about<br/>350 frames"]
  pick --> draft["Draft the labels"]
  draft --> fix["I correct them<br/>in CVAT"]
  fix --> train["I train on<br/>the desktop"]
  train --> test["Compare with<br/>the current model"]
  test -->|better| robot["Install on Herbie"]
  test -->|not better| pick
  robot --> run
```

The tool in [`tools/autonomy_herbie_data`](tools/autonomy_herbie_data) scores a
run, picks the frames worth labeling and drafts the labels. I review the labels,
train the model and decide whether it goes on the robot. A new model has to beat
the current one on the field run, a summer test set and a winter test set.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/herbie_core` | Planner, follow logic, hazards, safety gate, overlay drawing and tests |
| `src/herbie_nodes` | ROS 2 nodes, launch files, configuration and URDF |
| `src/herbie_interfaces` | Custom messages and services |
| `firmware/` | Arduino sketch and upload script |
| `tools/autonomy_herbie_data` | Field recordings to training data and model scores |
| `scripts/` | Field-run launcher and desktop buttons for Corebrum OS |
| `models/` | `herbie_seg.pt`, the path segmentation model |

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

These steps come from one robot. Expect to adapt them to yours.

<details>
<summary><b>Setup steps</b></summary>

1. Install ROS 2 Jazzy and the packages listed in
   [`src/herbie_nodes/package.xml`](src/herbie_nodes/package.xml).
2. Clone this repo to `~/herbie_ws`. Create a Python environment with
   `--system-site-packages`, PyTorch and Ultralytics. Keep NumPy at 1.26.4,
   because NumPy 2 breaks `cv_bridge`.
3. Create `~/herbie_setup/env.sh`, which the scripts source:

   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/venvs/herbie/bin/activate      # your Python environment
   if [ -f ~/herbie_ws/install/setup.bash ]; then source ~/herbie_ws/install/setup.bash; fi
   ```

4. Build the TensorRT engines on the robot. They only run on the GPU and TensorRT
   version they were built with. Ultralytics downloads `yolo26m.pt`:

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
7. Pair the DualSense over Bluetooth and install
   [`99-herbie-dualsense.rules`](src/herbie_nodes/config/99-herbie-dualsense.rules).
   Your user must be in the `input` group. Without this, the link check holds the
   motors at 0 in Manual.

</details>

```bash
cd ~/herbie_ws
source ~/herbie_setup/env.sh
python -m colcon build --symlink-install
source ~/herbie_setup/env.sh

# Camera and all nodes, but no serial port: the motors cannot move
ros2 launch herbie_nodes herbie_field.launch.py dry_run:=true

# Live: this can move the motors
ros2 launch herbie_nodes herbie_field.launch.py
```

> [!IMPORTANT]
> If `foxglove_bridge` is installed, the field launch starts it on port 8766.
> Other devices on the network can then view the camera and send commands. Use a
> network you trust, or add `foxglove:=false`.

### Controls

| Input | Action |
| --- | --- |
| Left stick | Throttle (Manual) |
| Right stick | Steering (Manual) |
| Cross | Manual |
| Square | Autonomous |
| Triangle | Person Follow |
| Circle | Locked Follow |
| L1 | Live overlay on or off |
| R1 | Mark this moment in the recording |
| L2 + R2 for 1 s | Stop and close the recording |

## Privacy

Run recordings contain unblurred video, so they stay on my own machines and are
not in this repo. Face blur for shared videos and training images is part of M6.

## About this project

I own the architecture, milestones, hardware and testing, and I run the field
tests. Claude Code helps implement the code.

In code comments, labels such as M3 or M5 refer to the milestones above, and
"test10.py" is the earlier single-script version. Some older notes use earlier
milestone numbers.

## License

[AGPL-3.0](LICENSE). Herbie uses
[Ultralytics](https://github.com/ultralytics/ultralytics), which is also
AGPL-3.0.
