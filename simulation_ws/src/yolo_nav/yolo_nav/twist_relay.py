#!/usr/bin/env python3
"""Converts TwistStamped from Nav2 to plain Twist for the Gazebo bridge."""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TwistStamped

class TwistRelay(Node):
    def __init__(self):
        super().__init__('twist_relay')
        self.pub = self.create_publisher(Twist, '/cmd_vel_unstamped', 10)
        self.sub = self.create_subscription(
            TwistStamped, '/cmd_vel', self.cb, 10)
        self.get_logger().info('TwistRelay ready')

    def cb(self, msg: TwistStamped):
        t = Twist()
        t.linear  = msg.twist.linear
        t.angular = msg.twist.angular
        self.pub.publish(t)

def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(TwistRelay())
    rclpy.shutdown()

if __name__ == '__main__':
    main()