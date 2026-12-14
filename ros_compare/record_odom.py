"""Subscribe to /odometry/filtered and write t, x, y, yaw, vx to CSV (system Python, ROS sourced)."""

import math
import signal
import sys

import rclpy
import rclpy.signals
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


class Rec(Node):
    def __init__(self, path):
        super().__init__('vse_odom_recorder', parameter_overrides=[])
        self.f = open(path, 'w')
        self.f.write('t,x,y,yaw,vx\n')
        self.n = 0
        self.create_subscription(Odometry, '/odometry/filtered', self.cb,
                                 QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE))

    def cb(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.f.write(f'{t:.4f},{m.pose.pose.position.x:.6f},{m.pose.pose.position.y:.6f},'
                     f'{yaw:.6f},{m.twist.twist.linear.x:.5f}\n')
        self.n += 1


def main():
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = Rec(sys.argv[1])
    stop = []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    signal.signal(signal.SIGINT, lambda *a: stop.append(1))
    while not stop and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
    node.f.close()
    node.destroy_node()
    rclpy.shutdown()
    print(f'recorded {node.n} messages')


if __name__ == '__main__':
    main()
