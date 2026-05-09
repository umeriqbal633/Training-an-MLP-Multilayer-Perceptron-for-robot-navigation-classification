#!/usr/bin/env python3
"""
wall_follower_node.py
=====================
ROS2 Humble node — ANN-guided wall-following robot.

Subscribes to /scan (sensor_msgs/LaserScan) from TurtleBot3's LIDAR.
Extracts front_distance and left_distance — the same 2 features the
Phase 1 sklearn pipeline was trained on.
Publishes geometry_msgs/Twist to /cmd_vel.

Topic graph:
    /scan  ──►  wall_follower_node  ──►  /cmd_vel
                        │
                        └── /wall_follower/prediction  (std_msgs/String)
                        └── /wall_follower/confidence  (std_msgs/Float32)
"""

import os
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False


# ── Velocity map: action label → (linear_x m/s, angular_z rad/s) ─────────────
VELOCITY_MAP = {
    'Move-Forward':      (0.30,   0.00),
    'Slight-Left-Turn':  (0.20,   0.30),
    'Slight-Right-Turn': (0.20,  -0.30),
    'Sharp-Right-Turn':  (0.05,  -0.90),
}

SAFE_STOP = (0.0, 0.0)


class WallFollowerNode(Node):

    def __init__(self):
        super().__init__('wall_follower_node')

        # ── Parameters (configurable via params.yaml) ─────────────────────────
        self.declare_parameter('model_path',       '')
        self.declare_parameter('label_encoder_path', '')
        self.declare_parameter('scan_topic',       '/scan')
        self.declare_parameter('cmd_vel_topic',    '/cmd_vel')
        self.declare_parameter('front_angle_deg',  30.0)   # ±° around 0° for front
        self.declare_parameter('left_angle_deg',   30.0)   # ±° around 90° for left
        self.declare_parameter('max_range_clamp',  5.0)    # clip sensor readings
        self.declare_parameter('publish_rate_hz',  10.0)

        model_path    = self.get_parameter('model_path').value
        le_path       = self.get_parameter('label_encoder_path').value
        scan_topic    = self.get_parameter('scan_topic').value
        cmd_topic     = self.get_parameter('cmd_vel_topic').value
        self.front_half = math.radians(self.get_parameter('front_angle_deg').value / 2)
        self.left_half  = math.radians(self.get_parameter('left_angle_deg').value  / 2)
        self.max_range  = self.get_parameter('max_range_clamp').value

        # ── Load sklearn pipeline ─────────────────────────────────────────────
        self.pipeline      = None
        self.label_encoder = None

        if not JOBLIB_OK:
            self.get_logger().error('joblib not installed — run: pip install joblib')
        elif not model_path or not os.path.exists(model_path):
            self.get_logger().error(
                f'Model not found at: "{model_path}"\n'
                'Set model_path parameter to the Phase 1 .pkl file.'
            )
        else:
            self.pipeline = joblib.load(model_path)
            self.get_logger().info(f'Loaded model: {model_path}')
            if le_path and os.path.exists(le_path):
                self.label_encoder = joblib.load(le_path)
                self.get_logger().info(f'Loaded label encoder: {le_path}')

        # ── QoS for LaserScan (sensor data — best effort) ─────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=5,
        )

        # ── Subscribers ───────────────────────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scan_callback, sensor_qos
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self.cmd_pub        = self.create_publisher(Twist,   cmd_topic,                       10)
        self.pred_pub       = self.create_publisher(String,  '/wall_follower/prediction',     10)
        self.conf_pub       = self.create_publisher(Float32, '/wall_follower/confidence',     10)

        self.get_logger().info(
            f'WallFollowerNode ready.\n'
            f'  Subscribing: {scan_topic}\n'
            f'  Publishing : {cmd_topic}'
        )

    # ── Scan callback ──────────────────────────────────────────────────────────
    def scan_callback(self, msg: LaserScan):
        front_dist = self._extract_range(msg, target_angle=0.0,    half_width=self.front_half)
        left_dist  = self._extract_range(msg, target_angle=math.pi / 2, half_width=self.left_half)

        if self.pipeline is None:
            # No model — apply a simple reactive rule as fallback
            action = self._reactive_fallback(front_dist, left_dist)
        else:
            action = self._infer(front_dist, left_dist)

        self._publish_cmd(action)
        self.get_logger().debug(
            f'front={front_dist:.3f}m  left={left_dist:.3f}m  → {action}'
        )

    # ── Feature extraction from LaserScan ─────────────────────────────────────
    def _extract_range(self, msg: LaserScan, target_angle: float, half_width: float) -> float:
        """Return the minimum valid range in [target_angle ± half_width]."""
        ranges     = np.array(msg.ranges, dtype=np.float32)
        angle_min  = msg.angle_min
        angle_inc  = msg.angle_increment
        n          = len(ranges)

        angles     = angle_min + np.arange(n) * angle_inc
        # Wrap angles to [-π, π]
        angles     = (angles + math.pi) % (2 * math.pi) - math.pi
        target_w   = (target_angle + math.pi) % (2 * math.pi) - math.pi

        mask = np.abs(angles - target_w) <= half_width
        valid = ranges[mask]
        valid = valid[(valid > msg.range_min) & (valid < msg.range_max) & np.isfinite(valid)]

        if len(valid) == 0:
            return self.max_range  # no reading → assume clear

        return float(np.clip(valid.min(), 0.0, self.max_range))

    # ── ANN inference ──────────────────────────────────────────────────────────
    def _infer(self, front_dist: float, left_dist: float) -> str:
        x          = np.array([[front_dist, left_dist]], dtype=np.float32)
        pred_enc   = self.pipeline.predict(x)[0]
        pred_prob  = self.pipeline.predict_proba(x)[0]
        confidence = float(pred_prob.max())

        if self.label_encoder is not None:
            label = str(self.label_encoder.inverse_transform([pred_enc])[0])
        else:
            label = str(pred_enc)

        # Publish prediction metadata
        pred_msg       = String(); pred_msg.data = label
        conf_msg       = Float32(); conf_msg.data = confidence
        self.pred_pub.publish(pred_msg)
        self.conf_pub.publish(conf_msg)

        return label

    # ── Reactive fallback (no model loaded) ───────────────────────────────────
    def _reactive_fallback(self, front: float, left: float) -> str:
        if front < 0.4:
            return 'Sharp-Right-Turn'
        if front < 0.7:
            return 'Slight-Right-Turn'
        if left > 1.0:
            return 'Slight-Left-Turn'
        return 'Move-Forward'

    # ── Twist publisher ────────────────────────────────────────────────────────
    def _publish_cmd(self, action: str):
        lin_x, ang_z = VELOCITY_MAP.get(action, SAFE_STOP)
        twist             = Twist()
        twist.linear.x    = float(lin_x)
        twist.angular.z   = float(ang_z)
        self.cmd_pub.publish(twist)

    def _stop(self):
        self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = WallFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down — stopping robot.')
        node._stop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
