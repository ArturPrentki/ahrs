# Clean setup: lab PC + robot Jetson, InEKF with the MicroStrain CV7

Layout: the CV7 is plugged into the robot's Jetson, which runs only the MicroStrain driver (container
`state-estimator-imu`). The lab PC runs everything else (container `state-estimator`: Unitree hardware plugin,
estimator, whole-body controller, stand_up, gait generator) over the Ethernet cable to the robot, with the same `ROS_DOMAIN_ID`.

What was tested on the real robot: the IMU stream over the cable (500 Hz, max gap about 3 ms), the axes and the
tilt of the CV7 (checked against a spirit level), and `stand_up` moving the real legs once the Unitree settings
reached the launch. **Not tested with the real legs:** the estimator, the whole-body controller and the gait. The
earlier `/odom` numbers (height 0.296 m, velocity about 0.002 m/s) came from a launch whose plugin was still on the
simulator settings, so they only confirm the IMU side (roll and pitch matched the raw CV7), not the leg kinematics.
Repeat section 5, steps 4 and 5, on the real legs before any walking.

## 1. Get the code (lab PC, host)

All changes of this setup are already applied on this branch (see [CHANGES.md](CHANGES.md) for what changed and why):

```bash
git clone -b real-imu-inekf-setup https://github.com/ArturPrentki/ahrs.git state_estimator
cd state_estimator
```

The driver `src/microstrain_inertial` (ros2-4.10.0, with its submodules) is part of the repository.

## 2. Network

**Lab PC:** the cable to the robot gets a fixed address in the robot's subnet, for example `192.168.123.222/24`.
Note the interface name (`ip -br addr`); it is written `<interface>` below.

**Jetson (`192.168.123.18`), once:** remove the dead default route, permanently:

```bash
nmcli -f NAME,DEVICE con show --active                     # name of the eth0 connection
sudo nmcli con mod "Wired connection 1" ipv4.never-default yes
sudo nmcli con up "Wired connection 1"
ip route                                                   # no "default via 192.168.123.1" line
ip neigh | grep -v REACHABLE                               # nothing
```

Without this the IMU rate collapses as soon as the PC subscribes (stalls of about 3 s).

## 3. Lab PC: settings, image, workspace

```bash
cp .env.example .env          # ROS_DOMAIN_ID=37, UNITREE_NETWORK_INTERFACE=<your interface>, UNITREE_DOMAIN=0
xhost +local:docker
docker compose up -d --build                    # first build 10-15 minutes
docker exec -it state-estimator bash
```

Inside the container:

```bash
cd /gardo_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-skip microstrain_inertial_rqt microstrain_inertial_examples
source install/setup.bash
cmake -S tools/release_sport -B tools/release_sport/build && cmake --build tools/release_sport/build -j4
```

(Do not start a MicroStrain driver on the PC; the one on the Jetson publishes `/imu/data_raw`.)
No other container may control the robot: `docker ps -a`, and `docker stop` any other one that runs a
`ros2_control_node` (check with `docker exec <name> pgrep -af ros2_control_node`), after asking its owner.

## 4. Jetson: the IMU driver (no internet on the Jetson)

On the lab PC (internet, Docker; the first build is slow, it emulates arm64 with QEMU):

```bash
bash scripts/build_imu_image_for_jetson.sh user@192.168.123.18      # builds, saves, copies to ~/imu on the Jetson
```

On the Jetson:

```bash
cd ~/imu
sudo docker load < state-estimator-imu_arm64.tar.gz
sudo docker run -d --name state-estimator-imu --restart unless-stopped --network host --privileged --pull never \
  -e ROS_DOMAIN_ID=37 -v /dev:/dev -v $HOME/imu/microstrain.yml:/config/microstrain.yml:ro \
  state-estimator-imu:latest /bin/bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash; until compgen -G "/dev/ttyACM*" >/dev/null || [ -e /dev/microstrain ]; do echo "waiting for the IMU port..."; sleep 1; done; exec ros2 launch microstrain_inertial_driver microstrain_launch.py params_file:=/config/microstrain.yml'
sudo docker logs --tail 30 state-estimator-imu          # ends with "Node activated"
sudo docker exec state-estimator-imu printenv ROS_DOMAIN_ID    # 37, the same as the PC
```

(`docker-compose.imu-run.yml` does the same with compose, if the compose plugin is installed there.)
Changing the driver settings: edit `~/imu/microstrain.yml`, then `sudo docker restart state-estimator-imu`.

Check on the lab PC, in the container:

```bash
ros2 daemon stop; ros2 topic list --no-daemon | grep imu       # /imu/data and /imu/data_raw
python3 /gardo_ws/tools/imu_rate.py                            # about 500 Hz, max gap < 50 ms, for a minute
python3 /gardo_ws/tools/imu_avg.py                             # robot still: |a| about 9.8, z positive
```

`ros2 topic list` can show nothing through a stale daemon; `ros2 daemon stop` and `--no-daemon` fix that.
The Jetson clock is wrong after every restart (stamps from 2024). The estimator uses stamp differences, so it
does not matter for it; set the time or use `chrony` if anything compares stamps with the PC.

## 5. Start the robot

Every time, in this order. **Robot hanging in the harness with the feet just off the ground, e-stop in hand.**

1. No other stack controls the robot (section 3).
2. Release the motion service (the robot goes limp, and it is back after every robot restart):

   ```bash
   T=/gardo_ws/tools/release_sport/build/release_sport
   $T 0 <interface> check        # read only: says whether a service is active
   $T 0 <interface> release      # the legs go LIMP
   $T 0 <interface> check        # "No motion service active (released)"
   ```

3. Launch, with the settings on the same command line (the legs move now: lying pose, then stand pose, 6 s):

   ```bash
   UNITREE_NETWORK_INTERFACE=<interface> UNITREE_DOMAIN=0 ros2 launch go2_description launch.mujoco.py
   ```

   In a second terminal, check that the launch really got them (a wrong result means the plugin talks to the simulator settings):

   ```bash
   ros2 param get /robot_state_publisher robot_description | grep -o -E 'name="domain">[^<]*|network_interface">[^<]*'
   # name="domain">0   and   network_interface"><interface>
   ```

4. Lower the robot until the feet carry the weight, harness taut. Keep it **completely still**, then the estimator alone:

   ```bash
   ros2 control switch_controllers --activate state_estimator       # "InEKF initialised (2000 samples)" in the launch terminal
   ros2 topic echo /odom --once --field pose.pose                   # z about 0.3 m
   ros2 control switch_controllers --deactivate state_estimator
   ```

   Roll and pitch in `/odom` follow the real tilt (a floor that is not level shows up as a few degrees).
   Stop if the height, roll or pitch are far off, or the velocity is not near zero.

5. Whole-body controller together with the estimator (robot standing and still; skip step 4 on repeat runs):

   ```bash
   ros2 control switch_controllers --deactivate stand_up --activate whole_body_controller state_estimator
   ros2 control list_controllers
   ```

6. Gait, slowly. Send each command alone and wait about 10 s (the stop command replaces the previous one at once):

   ```bash
   ros2 run walk_pattern_generator raibert                          # steps in place
   ros2 topic pub --once /vel_cmd geometry_msgs/msg/Twist "{linear: {x: 0.1}}"
   ros2 topic pub --once /vel_cmd geometry_msgs/msg/Twist "{}"      # stop
   ```

**Stop:** zero `/vel_cmd`, Ctrl+C `raibert`, then back to `stand_up`:
`ros2 control switch_controllers --deactivate whole_body_controller state_estimator --activate stand_up`
(it first goes to the lying pose; not tested from walking), then damping on the remote.
**E-stop** from the remote if roll or pitch exceed about 25 degrees, the height leaves about 0.3 m, the legs strain,
or the log shows `IMU stale`.

## 6. Simulation on the same checkout

Leave `UNITREE_*` unset (defaults `lo` / 1), start `/root/unitree_mujoco/simulate/build/unitree_mujoco`, then the same
launch. In `go2_controllers.yaml` use `imu_source: "interface"` and `imu_calibrate_on_start: false` (the simulator's IMU).

## 7. Known problems and what they were

| Symptom | Cause |
|---|---|
| `/imu/data_raw` 200-500 Hz with gaps up to 3 s as soon as the PC subscribes | Jetson default route via a gateway that does not exist (section 2) |
| `ros2 topic list` shows no IMU topics although the Jetson driver runs | stale ROS daemon: `ros2 daemon stop`, `--no-daemon`; also check the domain on both sides |
| `ros2 topic hz ... --qos-reliability` is rejected | Jazzy's `hz` has no QoS options; use `tools/imu_rate.py` |
| `stand_up` does nothing to the real legs | `UNITREE_*` missing in that launch (plugin on `lo` / domain 1): check with the `param get` line |
| Robot does not go limp, strained motors, wrong pose | motion service not released, or another container controls the robot |
| z = -9.8 on a level robot | `use_enu_frame: true` with the CV7 mounted upside down: must be `false` |
| `Failed to configure PPS source` / `declination source` | CV7-AHRS has no GNSS: `filter_pps_source: 4`, `filter_declination_source: 1` |
| colcon: "generic dependency on 'sensor_msgs' is redundant" | `sensor_msgs` declared twice in `quadruped_estimators/package.xml` |
| Driver: `libnmea_msgs ... cannot open shared object file` | `rosdep install --from-paths src --ignore-src -r -y` (the new Dockerfile already has them) |
| `src` is empty in a recreated container | the repository was in `/tmp` and was cleared at a reboot; keep it under `~` |
| PC link to the robot drops for about 3 s, `dmesg` shows `Link status is: 0/1` | USB-Ethernet adapter or cable; use a PCIe port or another adapter, direct USB 3 port, strain relief |

## 8. Not done yet: RL

The estimator needs contact flags on `/foot_contacts` (`wbc_control_msgs/FootContactFlags`: `fl, fr, rl, rr`).
Until a message arrives, all four feet count as in contact. The gait generator does not publish this topic (its only
publisher is `/mpc_trajectory`); who publishes it today was not identified, and an RL policy will not publish it.
A node that publishes it from measured foot force (or another contact signal) is still to be written, and it is
needed before the velocity estimate can be trusted while the robot moves. Whether the hardware plugin exposes the
foot force was not checked. Activate the estimator in the stand pose, with the robot still.
