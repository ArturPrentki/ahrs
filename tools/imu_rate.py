#!/usr/bin/env python3
"""Subscribes to /imu/data_raw with best-effort QoS and prints, once per second,
the number of samples and the longest gap. Target: ~500 Hz, max gap < 50 ms."""
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class R(Node):
    def __init__(self):
        super().__init__('imu_rate')
        self.n = 0
        self.last = None
        self.maxgap = 0.0
        self.create_subscription(Imu, '/imu/data_raw', self.cb, qos_profile_sensor_data)
        self.create_timer(1.0, self.rep)

    def cb(self, m):
        now = time.monotonic()
        if self.last is not None:
            self.maxgap = max(self.maxgap, now - self.last)
        self.last = now
        self.n += 1

    def rep(self):
        print(f"{self.n:4d} Hz   max gap {self.maxgap * 1000:6.1f} ms", flush=True)
        self.n = 0
        self.maxgap = 0.0


rclpy.init()
rclpy.spin(R())
