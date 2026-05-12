<h1>
Open-Vocabulary Semantic Room Navigation on a Resource-Constrained Mobile Robot Using YOLO-World Context Classification
</h1>

## Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Hardware](#-hardware)
- [Repository Structure](#-repository-structure)
- [Simulation Setup](#-simulation-setup-gazebo-harmonic)
- [Physical Deployment](#-physical-deployment)
- [How It Works](#-how-it-works)
- [Configuration & Tuning](#-configuration--tuning)
- [Demo Videos](#-demo-videos)
- [Authors](#-authors)

---

## Overview

Traditional mobile robots exploring unknown indoor environments are semantically blind as they exhaustively search every room regardless of context. Finding a refrigerator? The robot wastes equal time scanning the bathroom, office, and living room before finally reaching the kitchen.

Our project solves this by giving frontier exploration a brain. Using [YOLO-World](https://github.com/AILab-CVC/YOLO-World) for real-time open-vocabulary object detection, the robot:

1. **Peeks** into each room from the doorway
2. **Classifies** the room type by scoring visible context objects (toilet → bathroom, bookshelf → office, refrigerator → kitchen)
3. **Skips** rooms that don't match the target's expected environment (early semantic exit)
4. **Remembers** room classifications across missions so the second search goes directly to the right room

The system runs on a DJI RoboMaster EP Core with a Raspberry Pi 5 (no GPU), offloading YOLO-World inference to a laptop over Wi-Fi following the [VAMOS](https://arxiv.org/abs/2510.20818) hierarchical computation model.

<p align="center">
  <img src="docs/images/simulation/gazebo_world.png" width="500"/>
  <br/>
  <em>Four-room Gazebo simulation environment</em>
</p>

---

## Key Features

| Feature | Description |
|---|---|
| **Open-Vocabulary Detection** | Arbitrary target objects specified as text prompts at runtime (no retraining needed) |
| **Semantic Room Scoring** | Confidence-weighted spatial knowledge base maps detected objects to room types |
| **Early Semantic Exit** | Robot abandons a room within 20°–60° of rotation if evidence clearly says "wrong room" |
| **Persistent Spatial Memory** | Room classifications survive across sequential missions as Mission 2 goes directly to the right room |
| **Nav-Interrupt** | Target spotted mid-navigation? Nav2 goal is immediately cancelled, robot aligns and approaches |
| **Distributed Architecture** | Heavy inference on laptop, lightweight control on Pi 5 (VAMOS-inspired hierarchical split) |
| **Sim + Real** | Full Gazebo Harmonic simulation plus validated physical deployment |
| **Bbox Stop Heuristic** | Handles LiDAR-transparent objects (teddy bears!) by using bounding-box size as a stop criterion |

---

## System Architecture

The system splits computation across two devices connected via Wi-Fi on the same `ROS_DOMAIN_ID`:

```
┌─────────────────────────────────┐          Wi-Fi           ┌──────────────────────────────────┐
│       RASPBERRY PI 5            │    ◄──────────────►      │          LAPTOP                  │
│       (Robot-Side)              │    ROS_DOMAIN_ID=5       │       (Compute-Side)             │
│                                 │                          │                                  │
│  rplidar_ros ──► /scan          │ ─── /scan ─────────────► │  detector_node (YOLO-World)      │
│  rf2o_laser_odometry ──► /odom  │ ─── /odom ────────────►  │    ├─► /yolo_detection           │
│  AMCL + map_server              │ ─── /amcl_pose ────────► │    ├─► /yolo_context             │
│  Nav2 Stack                     │ ◄── NavigateToPose ───── │    └─► /yolo_debug_image         │
│  camera_bridge                  │ ─── /camera/compressed ► │                                  │
│  robomaster_bridge              │ ◄── /cmd_vel_nav ─────── │  search_navigate_node            │
│    └─► drive_speed(x,y,z)       │                          │    (State Machine + Scoring)     │
│                                 │                          │                                  │
│  Hardware:                      │                          │  rqt_image_view                  │
│  DJI RoboMaster EP Core         │                          │    (Debug visualization)         │
│  RPLiDAR A2M12                  │                          │                                  │
│  Onboard HD Camera              │                          │  Hardware:                       │
└─────────────────────────────────┘                          │  ASUS Zenbook 14X (CPU)          │
                                                             └──────────────────────────────────┘
```

**TF Tree:** `map` → `odom` → `base_link` → `lidar_link`

---

## Hardware

| Component | Details |
|---|---|
| **Robot Chassis** | DJI RoboMaster EP Core (mecanum-wheeled omnidirectional) |
| **LiDAR** | Slamtec RPLiDAR A2M12 (360°, 12m range) |
| **Camera** | RoboMaster EP Core onboard HD camera (H.264 stream via PyAV) |
| **Onboard Compute** | Raspberry Pi 5 (8GB) running Ubuntu 24.04 + ROS 2 Jazzy |
| **Base Station** | ASUS Zenbook 14X (Intel CPU, no dedicated GPU) |
| **Communication** | Wi-Fi (same network, `ROS_DOMAIN_ID=5`) |

---

## Repository Structure

```
.
├── README.md
├── LICENSE
├── .gitignore
│
├── simulation_ws/                    # Gazebo Harmonic simulation (runs entirely on laptop)
│   └── src/
│       └── yolo_nav/                 # Single-machine ROS 2 package
│           ├── yolo_nav/
│           │   ├── detector_node.py          # YOLO-World inference (subscribes to raw Image)
│           │   ├── search_navigate_node.py   # 8-state semantic navigator
│           │   └── twist_relay.py            # TwistStamped → Twist for Gazebo bridge
│           ├── launch/
│           │   ├── sim_world.launch.py       # Gazebo world + robot spawn + ROS-GZ bridge
│           │   └── nav2_bringup.launch.py    # AMCL + Nav2 stack
│           ├── config/
│           │   ├── nav2_params.yaml          # Nav2 config (MPPI controller, simulation)
│           │   └── bridge_config.yaml        # ROS ↔ Gazebo topic bridge
│           ├── worlds/
│           │   ├── semantic_world.sdf        # 4-room apartment with furniture
│           │   └── yolo_demo.sdf             # Alternative demo world
│           ├── maps/
│           │   ├── semantic_apartment_map.pgm
│           │   └── semantic_apartment_map.yaml
│           ├── package.xml
│           ├── setup.py
│           └── setup.cfg
│
├── robot_ws/                         # Raspberry Pi 5 workspace (physical robot)
│   └── src/
│       ├── robomaster_bridge/        # ROS 2 ↔ RoboMaster SDK bridge
│       │   ├── robomaster_bridge/
│       │   │   └── cmd_vel_bridge.py         # Twist → drive_speed() at 20Hz
│       │   ├── launch/
│       │   │   └── robomaster_bridge_launch.py
│       │   ├── package.xml
│       │   ├── setup.py
│       │   └── setup.cfg
│       │
│       ├── vamos_nav/                # Camera streaming package (Pi-side)
│       │   ├── vamos_nav/
│       │   │   └── camera_bridge.py          # H.264 decode → JPEG compress → publish
│       │   ├── launch/
│       │   │   └── pi_affordance.launch.py   # All-in-one Pi launch (LiDAR + Nav2 + camera)
│       │   ├── package.xml
│       │   ├── setup.py
│       │   └── setup.cfg
│       │
│       └── my_robot_nav/             # Nav2 configuration package (ament_cmake)
│           ├── config/
│           │   ├── nav2_params.yaml          # Nav2 config (RPP controller, real robot)
│           │   └── nav2_config.rviz          # RViz2 layout with all topics
│           ├── launch/
│           │   ├── nav_bringup.launch.py     # RSP + RF2O + AMCL + Nav2
│           │   └── robot_state_launch.py
│           ├── maps/
│           │   ├── map_rcs_lab.pgm           # SLAM Toolbox occupancy grid
│           │   └── map_rcs_lab.yaml
│           ├── urdf/
│           │   └── my_robot.urdf             # base_link → lidar_link transform
│           ├── CMakeLists.txt
│           └── package.xml
│
├── laptop_ws/                        # Laptop (base station) workspace
│   └── src/
│       └── vamos_nav/                # Inference + state machine package
│           ├── vamos_nav/
│           │   ├── detector_node.py          # YOLO-World on compressed images (threaded)
│           │   ├── search_navigate_node.py   # 10-state semantic navigator (physical)
│           │   └── lab_detector.py           # Standalone detection tester/debugger
│           ├── launch/
│           │   └── laptop_brain.launch.py    # detector_node + RViz2 + rqt_image_view
│           ├── package.xml
│           ├── setup.py
│           └── setup.cfg
│
└── docs/
    └── images/
        ├── simulation/               # Gazebo screenshots
        └── physical/                  # Real-world deployment photos
```

---

## Simulation Setup (Gazebo Harmonic)

### Prerequisites

- **Ubuntu 24.04** with ROS 2 Jazzy
- **Gazebo Harmonic** (shipped with Jazzy)
- **TurtleBot3 packages** (for the WafflePi model in sim)
- **Python packages**: `ultralytics`, `opencv-python`, `torch`

### Installation

```bash
# 1. Install ROS 2 dependencies
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    ros-jazzy-turtlebot3-gazebo ros-jazzy-turtlebot3-description \
    ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge ros-jazzy-slam-toolbox

# 2. Install Python dependencies
pip3 install ultralytics opencv-python torch

# 3. Download YOLO-World weights (place in simulation_ws/ root)
# The model auto-downloads on first run, or manually:
# wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-worldv2.pt

# 4. Build the workspace
cd simulation_ws
colcon build --symlink-install
source install/setup.bash
```

### Running the Simulation

**Terminal 1**: Launch Gazebo world + robot:
```bash
export TURTLEBOT3_MODEL=waffle_pi
ros2 launch yolo_nav sim_world.launch.py
```

**Terminal 2**: Launch Nav2 stack:
```bash
ros2 launch yolo_nav nav2_bringup.launch.py
```

**Terminal 3**: Open RViz2, then set the **2D Pose Estimate**:
```bash
rviz2
# Load the map topic, set initial pose manually
```

**Terminal 4**: Start YOLO-World detector:
```bash
ros2 run yolo_nav detector_node
```

**Terminal 5**: Start the semantic navigator:
```bash
# Semantic mode (default):
ros2 run yolo_nav search_navigate_node

# Baseline mode (exhaustive search, for comparison):
ros2 run yolo_nav search_navigate_node --ros-args -p use_semantic_map:=false
```

---

## Physical Deployment

### Prerequisites (Raspberry Pi 5)

```bash
# ROS 2 Jazzy (full install on Ubuntu 24.04 for Pi)
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    ros-jazzy-robot-state-publisher ros-jazzy-slam-toolbox

# RPLiDAR driver
sudo apt install ros-jazzy-rplidar-ros

# RF2O laser odometry
sudo apt install ros-jazzy-rf2o-laser-odometry

# RoboMaster SDK
pip3 install robomaster av
```

### Prerequisites (Laptop)

```bash
sudo apt install ros-jazzy-rqt-image-view
pip3 install ultralytics opencv-python torch
```

### Network Setup

Both the Pi 5 and laptop must be on the same Wi-Fi network and share the same ROS domain:

```bash
# Add to ~/.bashrc on BOTH devices:
export ROS_DOMAIN_ID=5
```

### Running the Physical System

#### On Raspberry Pi 5 (4 terminals):

```bash
# Terminal 1: LiDAR
ros2 launch rplidar_ros rplidar_a2m12_launch.py

# Terminal 2: RoboMaster chassis bridge
ros2 launch robomaster_bridge robomaster_bridge.launch.py

# Terminal 3: Camera stream
ros2 run vamos_nav camera_bridge

# Terminal 4: Nav2 full stack (AMCL + planner + controller)
ros2 launch my_robot_nav nav_bringup.launch.py
```

#### On Laptop (3 terminals):

```bash
# Terminal 1: Open RViz2, then immediately do 2D Pose Estimate
rviz2 -d <path_to>/nav2_config.rviz

# Terminal 2: YOLO-World detector
ros2 run vamos_nav detector_node

# Terminal 3: Semantic state machine
ros2 run vamos_nav search_navigate_node

# Terminal 4: Debug image viewer
ros2 run rqt_image_view rqt_image_view
# Select topic: /yolo_debug_image/compressed
```

---

## How It Works

### State Machine (Physical Deployment)

```
START ─► WAITING_FOR_POSE ─► NAVIGATING ─┬─► CLASSIFYING ─┬─► WRONG_ROOM ──► NAVIGATING (next zone)
                                          │                │
                                          │                ├─► NAVIGATING_INSIDE ─► SEARCHING
                                          │                │
                                          │                └─► ALIGNING (target spotted mid-scan)
                                          │
                                          └─► SEARCHING ───┬─► ALIGNING ─► APPROACHING ─► REACHED
                                                           │
                                                           └─► NAVIGATING (360° done, not found)

REACHED ─┬─► next target ─► NAVIGATING
         └─► all found   ─► DONE
```

### Semantic Room Scoring

When the robot arrives at a room entry waypoint, it performs a classification scan. Detected objects are scored against a spatial weight matrix.

The room score is computed as:

$$S_r = \sum_{c \in \mathcal{D}} w_{r,c} \cdot \hat{p}_c$$

where $\mathcal{D}$ is the set of detected classes, $w_{r,c}$ is the spatial weight, and $\hat{p}_c$ is the accumulated confidence (capped at 3.0).

### Early Semantic Exit

Rather than completing a full 180° scan, the system evaluates evidence continuously:

- **Early wrong-room exit:** Leading room score > 2.0, margin > 1.5, and expected room scores ≤ 0.0 → skip immediately
- **Early correct-room confirmation:** Expected room is leading with score > 2.0 and margin > 1.5 → begin full search

In practice, exclusive high-weight objects (toilet, bookshelf, refrigerator) are detectable within 20°–60° of rotation, making early exit the common case.

### Persistent Spatial Memory

After Mission 1 classifies all rooms:
```
corridor_a → office
corridor_b → kitchen
corridor_c → sports
corridor_d → misc
```

Mission 2 (e.g., "find the racquet") consults memory, knows `sports` = `corridor_c`, and navigates directly there (zero wasted exploration).

---

## Configuration & Tuning

### Key Parameters (`search_navigate_node`)

| Parameter | Default | Description |
|---|---|---|
| `use_semantic_map` | `true` | Enable semantic mode (`false` = baseline exhaustive search) |
| `targets` | `['teddy bear', 'racquet']` | Ordered list of objects to find |
| `confidence_threshold` | `0.28` | Min YOLO confidence to consider a detection valid |
| `rotate_speed` | `0.25` | Angular velocity during classification scan (rad/s) |
| `classify_scan_sweep_deg` | `180.0` | Max sweep angle for classification |
| `classify_dwell_s` | `10.0` | Max time for classification scan |
| `early_exit_min_rotation_deg` | `30.0` | Min rotation before early exit is allowed |
| `early_exit_correct_score` | `2.0` | Score threshold for early correct confirmation |
| `early_exit_wrong_score` | `2.0` | Score threshold for early wrong exit |
| `stop_distance_m` | `1.50` | LiDAR stop distance when approaching target |
| `nav_max_retries` | `3` | Navigation retry count on failure |

### Key Parameters (`detector_node`)

| Parameter | Default | Description |
|---|---|---|
| `model_path` | `yolov8s-worldv2.pt` | Path to YOLO-World weights |
| `inference_width` | `640` | Resize width for inference (reduces latency) |
| `inference_height` | `360` | Resize height for inference |
| `max_inference_fps` | `10.0` | Cap on inference rate |
| `jpeg_quality` | `75` | Debug image compression quality |

### YOLO-World Prompt Tuning

YOLO-World is highly sensitive to the exact wording of text prompts (CLIP embedding distance). For example:
- `"hat"` → confidence 0.2–0.4
- `"blue hat"` → confidence 0.8+

This is a zero-cost tuning parameter: iterate on prompt text, not model weights.

---

## Demo Videos

Full demonstration playlist including simulation and physical deployment:

**[YouTube Playlist](https://www.youtube.com/playlist?list=PLpWSDGkGGVYnG5sk_4Eymh97jD4NGtnED)**

---

### Related Work

- **YOLO-World**: Cheng et al., "YOLO-World: Real-Time Open-Vocabulary Object Detection," CVPR 2024
- **VLFM**: Yokoyama et al., "Vision-Language Frontier Maps for Zero-Shot Semantic Navigation," ICRA 2024
- **VAMOS**: Castro et al., "VAMOS: A Hierarchical Vision-Language-Action Model for Capability-Modulated and Steerable Navigation," arXiv 2025
- **SemExp**: Chaplot et al., "Object Goal Navigation using Goal-Oriented Semantic Exploration," NeurIPS 2020
- **RF2O**: Jaimez et al., "Planar Odometry from a Radial Laser Scanner," ICRA 2016

---

## Authors

- **Muhammad Hussain Habib Chaudhry**: [@Hussain004](https://github.com/Hussain004) · [27100016@lums.edu.pk](mailto:27100016@lums.edu.pk)
- **Umar Habib**: [@umar-1000](https://github.com/umar-1000) · [27100021@lums.edu.pk](mailto:27100021@lums.edu.pk)

Department of Computer Science, Lahore University of Management Sciences (LUMS)
