#!/usr/bin/env python3
"""
sensor_bridge_node.py
=====================
Utility node with two modes:

  MODE 1 — CSV Replay (default)
    Reads rows from the Phase 1 dataset CSV and republishes them as
    fake LaserScan messages so wall_follower_node can be tested without
    a real robot or running Gazebo.

  MODE 2 — Live Monitor
    Subscribes to /scan and /wall_follower/prediction and prints a
    real-time table of sensor readings + model decisions to the terminal.

Usage:
    # CSV replay (headless testing)
    ros2 run wall_follower_ros2 sensor_bridge_node --ros-args -p mode:=replay

    # Live monitor
    ros2 run wall_follower_ros2 sensor_bridge_node --ros-args -p mode:=monitor
"""

import os
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32

try:
    import pandas as pd
    PANDAS_OK = True
except ImportError:
    PANDAS_OK = False


class SensorBridgeNode(Node):

    def __init__(self):
        super().__init__('sensor_bridge_node')

        self.declare_parameter('mode',       'replay')   # 'replay' | 'monitor'
        self.declare_parameter('csv_path',   '')
        self.declare_parameter('replay_hz',  10.0)
        self.declare_parameter('loop',       True)

        self.mode       = self.get_parameter('mode').value
        csv_path        = self.get_parameter('csv_path').value
        replay_hz       = self.get_parameter('replay_hz').value
        self.loop       = self.get_parameter('loop').value

        if self.mode == 'replay':
            self._init_replay(csv_path, replay_hz)
        else:
            self._init_monitor()

    # ── MODE 1: CSV Replay ────────────────────────────────────────────────────
    def _init_replay(self, csv_path: str, hz: float):
        if not PANDAS_OK:
            self.get_logger().error('pandas not installed.')
            return

        if not csv_path or not os.path.exists(csv_path):
            self.get_logger().error(f'CSV not found: "{csv_path}"')
            return

        import pandas as pd
        df = pd.read_csv(csv_path)
        feature_cols  = df.columns[:-1].tolist()
        self.rows     = df[feature_cols].values.astype(np.float32)
        self.row_idx  = 0

        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        self.timer    = self.create_timer(1.0 / hz, self._replay_tick)
        self.get_logger().info(
            f'CSV Replay mode: {len(self.rows)} rows at {hz} Hz\n'
            f'  Features: {feature_cols}'
        )

    def _replay_tick(self):
        row = self.rows[self.row_idx]
        self.row_idx = (self.row_idx + 1) % len(self.rows)
        if self.row_idx == 0 and not self.loop:
            self.get_logger().info('Replay finished.')
            self.timer.cancel()
            return

        # Build a synthetic LaserScan from front/left distances
        # 360 rays, all set to max_range except front (0°) and left (90°)
        front_dist = float(row[0])
        left_dist  = float(row[1]) if len(row) > 1 else 1.0
        n_rays     = 360
        max_r      = 5.0
        ranges     = [max_r] * n_rays

        # angle_min=-π → index 180 = 0° (front), index 270 = 90° (left)
        for i in range(165, 196):
            ranges[i % n_rays] = front_dist

        for i in range(255, 286):
            ranges[i % n_rays] = left_dist

        msg               = LaserScan()
        msg.header.stamp  = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_scan'
        msg.angle_min     = -math.pi
        msg.angle_max     =  math.pi
        msg.angle_increment = (2 * math.pi) / n_rays
        msg.range_min     = 0.1
        msg.range_max     = max_r
        msg.ranges        = ranges
        self.scan_pub.publish(msg)

    # ── MODE 2: Live Monitor ──────────────────────────────────────────────────
    def _init_monitor(self):
        self.last_prediction = 'Waiting...'
        self.last_confidence = 0.0
        self.last_front      = 0.0
        self.last_left       = 0.0

        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=5,
        )
        self.create_subscription(LaserScan, '/scan',                      self._scan_cb,  sensor_qos)
        self.create_subscription(String,    '/wall_follower/prediction',  self._pred_cb,  10)
        self.create_subscription(Float32,   '/wall_follower/confidence',  self._conf_cb,  10)
        self.create_timer(0.5, self._print_status)
        self.get_logger().info('Monitor mode — watching /scan + /wall_follower/prediction')

    def _scan_cb(self, msg: LaserScan):
        ranges = np.array(msg.ranges)
        valid  = ranges[(ranges > msg.range_min) & (ranges < msg.range_max) & np.isfinite(ranges)]

        def sector_min(center_deg, half_deg):
            center_r = math.radians(center_deg)
            half_r   = math.radians(half_deg)
            ai       = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
            ai       = (ai + math.pi) % (2 * math.pi) - math.pi
            c        = (center_r + math.pi) % (2 * math.pi) - math.pi
            mask     = np.abs(ai - c) <= half_r
            v        = ranges[mask]
            v        = v[(v > msg.range_min) & (v < msg.range_max) & np.isfinite(v)]
            return float(v.min()) if len(v) > 0 else 5.0

        self.last_front = sector_min(0,  15)
        self.last_left  = sector_min(90, 15)

    def _pred_cb(self, msg: String):    self.last_prediction = msg.data
    def _conf_cb(self, msg: Float32):   self.last_confidence = msg.data

    def _print_status(self):
        print(
            f'\r  Front={self.last_front:.3f}m  '
            f'Left={self.last_left:.3f}m  '
            f'→  {self.last_prediction:<22}  '
            f'({self.last_confidence*100:.1f}%)',
            end='', flush=True
        )


def main(args=None):
    rclpy.init(args=args)
    node = SensorBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
