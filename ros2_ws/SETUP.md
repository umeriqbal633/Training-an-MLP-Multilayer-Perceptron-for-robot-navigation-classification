# Phase 3 Setup Guide — ROS2 Humble + Gazebo + TurtleBot3
**ANN-Guided Wall-Following Robot · Umer Iqbal (i242528)**

---

## Prerequisites

- Windows 11 with WSL2 installed (Ubuntu 22.04 distro recommended)
- Phase 1 notebook already run — `.pkl` files in `models/`

---

## Step 1 — Open WSL2

```powershell
# In Windows PowerShell or Terminal
wsl
```

All commands below run **inside WSL2 (Ubuntu)**.

---

## Step 2 — Install ROS2 Humble

```bash
# Set locale
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# Add ROS2 apt repository
sudo apt install -y software-properties-common curl
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
     -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
     http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
     | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# Install ROS2 Humble Desktop (includes Gazebo, RViz2)
sudo apt update
sudo apt install -y ros-humble-desktop

# Source ROS2 in every shell session
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

---

## Step 3 — Install TurtleBot3 + Gazebo packages

```bash
sudo apt install -y \
    ros-humble-turtlebot3 \
    ros-humble-turtlebot3-gazebo \
    ros-humble-turtlebot3-description \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-gazebo-ros2-control \
    python3-colcon-common-extensions \
    python3-rosdep

# Set TurtleBot3 model (add to ~/.bashrc)
echo "export TURTLEBOT3_MODEL=waffle_pi" >> ~/.bashrc
source ~/.bashrc
```

---

## Step 4 — Install Python ML dependencies in WSL2

```bash
sudo apt install -y python3-pip
pip3 install scikit-learn joblib numpy pandas
```

---

## Step 5 — Copy the project into WSL2

Windows drives are accessible at `/mnt/c/` in WSL2.

```bash
# Copy the entire project to your WSL2 home directory
cp -r /mnt/c/Users/PMLS/Downloads/wall-following-robot-portfolio ~/wall-following-robot-portfolio
cd ~/wall-following-robot-portfolio
```

---

## Step 6 — Set model paths in params.yaml

```bash
# Edit config to point to your .pkl files
nano ros2_ws/src/wall_follower_ros2/config/params.yaml
```

Update these two lines:
```yaml
model_path:         "/root/wall-following-robot-portfolio/models/best_model_pipeline.pkl"
label_encoder_path: "/root/wall-following-robot-portfolio/models/label_encoder.pkl"
```

---

## Step 7 — Build the ROS2 workspace

```bash
cd ~/wall-following-robot-portfolio/ros2_ws

# Initialise rosdep (first time only)
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# Build
colcon build --symlink-install

# Source the workspace
echo "source ~/wall-following-robot-portfolio/ros2_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

---

## Step 8 — Run the full simulation

```bash
# Terminal 1 — Full simulation (Gazebo + TurtleBot3 + ANN node)
ros2 launch wall_follower_ros2 simulation.launch.py \
    model_path:=/root/wall-following-robot-portfolio/models/best_model_pipeline.pkl \
    label_encoder_path:=/root/wall-following-robot-portfolio/models/label_encoder.pkl
```

Gazebo will open showing the maze world. After ~5 seconds the ANN node starts and the robot begins navigating.

---

## Step 9 — Monitor predictions (optional, new terminal)

```bash
# Terminal 2 — watch real-time sensor readings + model decisions
ros2 run wall_follower_ros2 sensor_bridge_node \
    --ros-args -p mode:=monitor
```

Or watch the raw topics:

```bash
ros2 topic echo /wall_follower/prediction
ros2 topic echo /wall_follower/confidence
ros2 topic echo /cmd_vel
```

---

## Step 10 — Headless testing (no Gazebo needed)

Test the ANN node using CSV replay — no simulation required:

```bash
# Terminal 1 — start the wall follower node
ros2 launch wall_follower_ros2 wall_follower.launch.py \
    model_path:=/root/wall-following-robot-portfolio/models/best_model_pipeline.pkl \
    label_encoder_path:=/root/wall-following-robot-portfolio/models/label_encoder.pkl

# Terminal 2 — replay the dataset CSV as fake sensor messages
ros2 run wall_follower_ros2 sensor_bridge_node --ros-args \
    -p mode:=replay \
    -p csv_path:=/root/wall-following-robot-portfolio/data/wall_following_2sensor.csv \
    -p replay_hz:=10.0

# Terminal 3 — watch predictions
ros2 topic echo /wall_follower/prediction
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `gazebo: command not found` | `sudo apt install -y gazebo` |
| `turtlebot3_gazebo` package missing | `sudo apt install ros-humble-turtlebot3-gazebo` |
| No display / GUI crashes | Enable WSLg: update Windows + WSL2 to latest, or use headless mode (Step 10) |
| `model_path` not found | Check the absolute path — Windows paths start with `/mnt/c/...` in WSL2 |
| Port conflict on 8501 | Dashboard from Phase 2 may be running — it doesn't conflict with ROS2 |

---

## Project structure after Phase 3

```
wall-following-robot-portfolio/
├── data/
├── models/               ← Phase 1 .pkl files
├── notebooks/            ← Phase 1 notebook
├── dashboard/            ← Phase 2 Streamlit app
└── ros2_ws/
    └── src/wall_follower_ros2/
        ├── wall_follower_ros2/
        │   ├── wall_follower_node.py    ← LIDAR → ANN → /cmd_vel
        │   └── sensor_bridge_node.py   ← CSV replay / live monitor
        ├── launch/
        │   ├── wall_follower.launch.py
        │   └── simulation.launch.py
        ├── worlds/maze_world.world
        ├── config/params.yaml
        ├── package.xml
        └── setup.py
```
