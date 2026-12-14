"""Write a rosbag2 (mcap) from a simulator log for the robot_localization baseline.

Run with the system Python and ROS 2 Jazzy sourced (not the project venv):
  python3 ros_compare/write_bag.py data/logs/haul_outage_s0.npz ros_compare/work/haul_outage_s0

Topics (all stamps = simulation time):
  /wheel/odom  nav_msgs/Odometry   twist.linear.x = wheel speed, vy = 0 (non-holonomic
                                   pseudo-measurement), frame base_link (rear axle)
  /imu/data    sensor_msgs/Imu     angular_velocity.z = gyro, linear_acceleration.x = accel;
                                   orientation unavailable (covariance[0] = -1)
  /gps/odom    nav_msgs/Odometry   pose.position x, y in the local frame 'odom'. This is
                                   what navsat_transform_node would output; the simulator
                                   already works in local ENU metres, so it is skipped.
"""

import json
import sys

import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Imu

ODO_SIGMA = 0.06
GNSS_SIGMA = 0.5
GYRO_SIGMA = 0.002
ACC_SIGMA = 0.05


def stamp(t):
    s = int(np.floor(t))
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)) % 1000000000)


def main(log_path, bag_dir):
    z = np.load(log_path, allow_pickle=False)
    t = z['t'].astype(float)
    imu = z['imu'].astype(float)
    odo = z['odo_v'].astype(float)
    gnss = z['gnss'].astype(float)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for i, (name, typ) in enumerate((('/wheel/odom', 'nav_msgs/msg/Odometry'),
                                     ('/imu/data', 'sensor_msgs/msg/Imu'),
                                     ('/gps/odom', 'nav_msgs/msg/Odometry'))):
        writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=typ,
                                                     serialization_format='cdr'))
    t_off = 1.0  # keep stamps away from zero (sim time 0 means "unset" in ROS)
    n = 0
    for k in range(len(t)):
        tk = t[k] + t_off
        ns = int(round(tk * 1e9))
        if np.isfinite(odo[k]):
            m = Odometry()
            m.header.stamp = stamp(tk)
            m.header.frame_id = 'odom'
            m.child_frame_id = 'base_link'
            m.twist.twist.linear.x = float(odo[k])
            cov = np.zeros(36)
            cov[0] = ODO_SIGMA ** 2
            cov[7] = 0.05 ** 2
            m.twist.covariance = cov.tolist()
            writer.write('/wheel/odom', serialize_message(m), ns)
            n += 1
        if np.isfinite(gnss[k, 0]):
            m = Odometry()
            m.header.stamp = stamp(tk)
            m.header.frame_id = 'odom'
            m.child_frame_id = 'base_link'
            m.pose.pose.position.x = float(gnss[k, 0])
            m.pose.pose.position.y = float(gnss[k, 1])
            m.pose.pose.orientation.w = 1.0
            cov = np.zeros(36)
            cov[0] = cov[7] = GNSS_SIGMA ** 2
            cov[14] = cov[21] = cov[28] = cov[35] = 1e6
            m.pose.covariance = cov.tolist()
            writer.write('/gps/odom', serialize_message(m), ns)
            n += 1
        if np.isfinite(imu[k, 0]):
            # IMU sample k covers [t_k, t_k+1]; stamp it at the interval centre.
            tm = tk + 0.5 * float(json.loads(str(z['meta']))['dt'])
            m = Imu()
            m.header.stamp = stamp(tm)
            m.header.frame_id = 'base_link'
            m.orientation_covariance[0] = -1.0
            m.angular_velocity.z = float(imu[k, 0])
            m.angular_velocity_covariance = [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, GYRO_SIGMA ** 2]
            m.linear_acceleration.x = float(imu[k, 1])
            m.linear_acceleration.y = 0.0
            m.linear_acceleration_covariance = [ACC_SIGMA ** 2, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
            writer.write('/imu/data', serialize_message(m), int(round(tm * 1e9)))
            n += 1
    del writer
    print(f'wrote {n} messages to {bag_dir}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
