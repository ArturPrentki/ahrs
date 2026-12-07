#!/usr/bin/env python3
"""Averages 2 s of /imu/data_raw (robot still) and prints mean acceleration, |a|, roll and pitch.
Convention: x forward, y left, z up. Level robot: z ~ +9.8, x ~ 0, y ~ 0."""
import math
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class A(Node):
    def __init__(self):
        super().__init__('imu_avg')
        self.s = [0.0, 0.0, 0.0]
        self.n = 0
        self.t0 = time.monotonic()
        self.create_subscription(Imu, '/imu/data_raw', self.cb, qos_profile_sensor_data)

    def cb(self, m):
        a = m.linear_acceleration
        self.s[0] += a.x
        self.s[1] += a.y
        self.s[2] += a.z
        self.n += 1


rclpy.init()
n = A()
while time.monotonic() - n.t0 < 2.0:
    rclpy.spin_once(n, timeout_sec=0.1)
if n.n == 0:
    raise SystemExit("no /imu/data_raw samples received")
x, y, z = (v / n.n for v in n.s)
print(f"samples {n.n}  mean x {x:.3f}  y {y:.3f}  z {z:.3f}  |a| {math.sqrt(x*x+y*y+z*z):.3f}")
print(f"roll  {math.degrees(math.atan2(y, z)):.2f} deg   pitch {math.degrees(math.atan2(-x, math.hypot(y, z))):.2f} deg")
