"""Standalone test sensor; runs only in Playwright's isolated ROS domain."""

import signal

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

rclpy.init()
node = Node("playwright_depth_fixture")
pub = node.create_publisher(Image, "/optional_camera/depth/image_raw", 10)


def publish():
    msg = Image(height=2, width=3, encoding="16UC1", step=6, data=bytes([232, 3] * 6))
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = "test_depth_optical"
    pub.publish(msg)


node.create_timer(1 / 30, publish)
stop = False


def stopping(*args):
    global stop
    stop = True


signal.signal(signal.SIGTERM, stopping)
try:
    while not stop and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
finally:
    node.destroy_node()
    rclpy.shutdown()
