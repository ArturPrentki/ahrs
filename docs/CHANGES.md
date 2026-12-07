# What changed, file by file

Baseline: the repository before this work (friend's code plus your vendored `src/microstrain_inertial`).
Target: contact InEKF with the MicroStrain CV7 on the robot, lab PC + Jetson (IMU driver only).

On the branch `real-imu-inekf-setup` items 1 to 9 are already applied; the table in section B is done by hand on the machines.

## A. Repository files

| # | File | What and why |
|---|---|---|
| 1 | `src/quadruped_estimators/src/contact_inekf_estimator.cpp` | **Replaced.** Final estimator, built on your newer code. IMU from the topic `/imu/data_raw` (`imu_source: "topic"`, best-effort QoS) or from the `imu_sensor` interfaces (`"interface"`). One propagation per new IMU sample, `dt` from the IMU stamps (fallback to the loop period above `imu_max_dt`), `imu_timeout` hold, start calibration (gyro bias + gravity roll/pitch), `auto_initial_pose`, all four legs passed to `setContacts` with their contact flags, cached URDF frames and joint indices, base-frame conversion with the IMU offset from the URDF, `odom -> base` TF. |
| 2 | `src/quadruped_estimators/include/quadruped_estimators/contact_inekf_estimator.hpp` | **Replaced.** Members and parameters for item 1 (includes `sensor_msgs/msg/imu.hpp`). |
| 3 | `src/quadruped_estimators/CMakeLists.txt` | **Edited.** `find_package(sensor_msgs REQUIRED)` and `sensor_msgs` in `ament_target_dependencies`. |
| 4 | `src/quadruped_estimators/package.xml` | **Edited.** `<depend>sensor_msgs</depend>`, added only if it is not declared yet (a second declaration makes colcon stop with "generic dependency on 'sensor_msgs' is redundant"). |
| 5 | `src/go2_description/config/go2_controllers.yaml` | **Edited.** Section `state_estimator` with the real-robot values: `imu_source: "topic"`, `imu_calibrate_on_start: true`, `imu_calibration_samples: 2000`, `noise_kinematics: 0.02`, rest as in the table below. Existing keys are updated, your other keys stay. |
| 6 | `src/go2_description/config/microstrain.yml` | **New.** CV7 driver config. Real parameter names of the ros2-4.10.0 driver: `filter_pps_source: 4` and `filter_declination_source: 1` (the CV7-AHRS has no GNSS), `filter_heading_source: 1`, `filter_enable_magnetometer_aiding: true`, `imu_data_raw_rate: 500`, `imu_data_rate: 100`. **`use_enu_frame: false`** because the CV7 is mounted upside down (that already is the 180 degree rotation about x; `true` would flip it twice and give z = -9.8). `publish_mount_to_frame_id_transform: false`. |
| 7 | `src/go2_description/xacro/ros2_control.xacro` | **Edited.** Two lines: `<param name="domain">$(optenv UNITREE_DOMAIN 1)</param>` and `<param name="network_interface">$(optenv UNITREE_NETWORK_INTERFACE lo)</param>`. The defaults are the simulation values, so `unitree_mujoco` still works; for the real robot the launch must see `UNITREE_DOMAIN=0` and `UNITREE_NETWORK_INTERFACE=<robot interface>`. Without them the plugin silently talks to `lo` / domain 1 and the real legs do nothing. |
| 8 | `docker-compose.yml` | **Replaced.** Container `state-estimator`, image `state-estimator:latest` (so the old `gardo-brains` container is untouched); `ROS_DOMAIN_ID`, `UNITREE_NETWORK_INTERFACE`, `UNITREE_DOMAIN` come from `.env`; mounts `build/`, `install/`, `log/` from the host (the build survives a container recreation) and `tools/`. |
| 8 | `Dockerfile` | **Replaced.** Baseline plus the driver's dependencies (`ros-jazzy-nmea-msgs`, `rtcm-msgs`, `diagnostic-updater`, `diagnostic-aggregator`, `libgeographiclib-dev`), `rosdep update`, and the workspace `install/setup.bash` sourced after the ROS underlay in `~/.bashrc`. |
| 8 | `.gitignore` | **Edited.** `/build/`, `/install/`, `/log/`, `.env`, `tools/release_sport/build/`. |
| 8 | `.env.example` | **New.** Copy to `.env`: `ROS_DOMAIN_ID=37`, `UNITREE_NETWORK_INTERFACE=<interface>`, `UNITREE_DOMAIN=0` (change the interface name to your PC's). |
| 8 | `tools/imu_rate.py`, `tools/imu_avg.py` | **New** (re-created, new versions of the scripts you used). Rate and longest gap of `/imu/data_raw`; 2 s average of the acceleration with roll and pitch. |
| 8 | `tools/release_sport/` | **New.** `release_sport.cpp` + `CMakeLists.txt`: checks (default) or releases the Go2 motion service through `MotionSwitcherClient`. `release` drops the joint torques. |
| 8 | `Dockerfile.jetson.imu`, `docker-compose.jetson.imu.yml`, `docker-compose.imu-run.yml`, `scripts/build_imu_image_for_jetson.sh` | **New.** Light aarch64 image with only the MicroStrain driver for the robot's Jetson (container `state-estimator-imu`), built on the PC with `docker buildx --platform linux/arm64`, copied to the Jetson with `docker save`/`load` (the Jetson has no internet). |
| 9 | `src/go2_description/xacro/robot.xacro` | **Edited.** The `imu_joint` (trunk to `imu_link`) goes from `xyz="0 0 0"` to `xyz="-0.05 0 0.099"`, the CV7 box. The script changes it only while it is still `0 0 0`; any other value is left alone and reported (see below). |

### The estimator parameters (item 5)

| Parameter | Value | Meaning |
|---|---|---|
| `imu_source` | `"topic"` (simulation with the built-in IMU: `"interface"`) | where gyro and accelerometer come from |
| `imu_topic` | `/imu/data_raw` | scaled gyro + accel; orientation is not used |
| `imu_timeout` / `imu_max_dt` | 0.2 s / 0.05 s | hold after 0.2 s without a sample; larger stamp gaps use the loop period |
| `imu_calibrate_on_start` | `true` (simulation: `false`) | robot still at activation: gyro bias and gravity direction |
| `imu_calibration_samples` | 2000 | 4 s at 500 Hz |
| `auto_initial_pose` / `initial_height` | `true` / 0.095 | base at x = y = 0, feet in contact at z = 0; the height is used only when `false` |
| `base_frame` / `imu_frame` | `"base"` / `"imu_link"` | frames in the URDF |
| `noise_gyro`, `noise_accel`, `noise_gyro_bias`, `noise_accel_bias`, `noise_contact` | 0.01, 0.1, 1e-5, 1e-4, 0.01 | starting values, tune from the CV7 datasheet |
| `noise_kinematics` | 0.02 | contacts are commanded, not measured: trust the legs a little less |

## 9. The CV7 in the URDF

`robot.xacro` must have a joint from the trunk to `imu_link` at the CV7's real position, and no
leftover temporary `e_IMU` names. Your working version had the position `xyz="-0.05 0 0.099"`, `rpy="0 0 0"`
(the earlier attachment `go2_description.urdf` still shows the old `e_IMU` joint with `0.99`, a typo for 0.099).
The `main` branch of the repository still had `xyz="0 0 0"`, which the script now sets. The result is:

```xml
<joint name="imu_joint" type="fixed">      <!-- use the name your robot.xacro already has -->
  <origin xyz="-0.05 0 0.099" rpy="0 0 0"/>
  <parent link="trunk"/>                   <!-- the parent your robot.xacro uses for the other links -->
  <child link="imu_link"/>
</joint>
<link name="imu_link"/>
```
Check: `ros2 run tf2_ros tf2_echo trunk imu_link` prints `-0.050 0.000 0.099`.
Leave `rpy` at `0 0 0`: the roll of about 3 degrees you measured came from the robot standing on an uneven floor, not from the box.

## B. Not files, but needed on the machines

| Where | What |
|---|---|
| Jetson | `sudo nmcli con mod "Wired connection 1" ipv4.never-default yes` and `sudo nmcli con up "Wired connection 1"`. The Jetson's default route pointed at a gateway (192.168.123.1) that does not exist; sending to the PC's lab-LAN address stalled DDS for about 3 s per ARP timeout (`/imu/data_raw` dropped to 200 Hz with gaps up to 3 s). After this: 500 Hz, max gap about 3 ms. |
| Jetson | Container `state-estimator-imu` with the **same `ROS_DOMAIN_ID` as the PC** (37). |
| PC, every start | `UNITREE_NETWORK_INTERFACE` and `UNITREE_DOMAIN` must be in the environment of the launch (see SETUP.md). |
| Robot, every power-up | The motion service (sport_mode) is back and must be released again with `tools/release_sport` (robot hanging in the harness). |
| Lab PC | No other container may run a `ros2_control_node` against the robot (we found one in `gardo-brains`): two controllers on `rt/lowcmd` give a wrong pose and strained motors. The Unitree link is shared, so `ROS_DOMAIN_ID` does not isolate it. |

## C. Superseded: do not apply

- `estimator_real_imu.patch`: replaced by item 1, 2 (the estimator was rebuilt on your newer code).
- `microstrain_imu.patch`: its launch arguments, the `hardware_unitree_sdk2` changes (external IMU inside the hardware plugin) and the `$(arg ...)` xacro were dropped. The estimator reads the topic itself, and the plugin stays as in the repository. Only its `microstrain.yml` lives on (item 6).
- `docs_docker.patch`: the Dockerfile and `.gitignore` parts are in items 8; the README text is replaced by SETUP.md.
- `README.md`, `REAL_ROBOT.md`, `JETSON.md` from earlier: still mention `gardo-brains` and the single-machine layout; SETUP.md replaces them for this setup.
- `Dockerfile.jetson`, `docker-compose.jetson.yml`, `scripts/make_unitree_env_configurable.sh`, `scripts/add_rviz_arg.py`, `scripts/configure_imu_pose.py`: the full stack on the Jetson (branch `jetson`) and the IMU-pose helper. Not used in the PC + Jetson-IMU setup.
