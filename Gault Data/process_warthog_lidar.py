"""
One pass over a Warthog bag: LiDAR scans + KISS-ICP poses, laid out like an Oxford site folder.

Unlike augment_with_kiss_icp.py this does not copy the bag, it only reads the LiDAR topic.
For every scan it runs KISS-ICP and writes
    <output>/individual_clouds_voxel_0.10m/cloud_<header stamp ns>.pcd   (voxelized, see --flip)
    <output>/slam_poses.csv   individual_cloud,timestamp,x,y,z,qx,qy,qz,qw   (same as Oxford)
so generate_loop_closure_labels.py and the baselines can treat it as one more site.

The Warthog LiDAR is mounted upside-down (roll 180 deg). KISS-ICP runs on the raw scan, since poses
only need to be self-consistent, but the saved clouds are rotated 180 deg about x so they are upright
like the Oxford scans the network was trained on. --no-flip keeps them raw.

Timestamps are the message header stamps, not the bag receive times (those lag by ~0.2 s for the
LiDAR and several seconds for the camera).
"""
import argparse
import os
import signal
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from kiss_icp.config import KISSConfig
from kiss_icp.config.config import DataConfig, MappingConfig
from kiss_icp.kiss_icp import KissICP
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augment_with_kiss_icp import decode_cloud, matrix_to_quaternion

DEFAULT_LIDAR_TOPIC = "/w200_0110/sensors/lidar3d_0/points"
FLIP_ABOUT_X = np.array([1.0, -1.0, -1.0])

stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True
    print("\nStop requested, finishing the current scan...")


def process(args):
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    voxel_folder = os.path.join(args.output_folder, f"individual_clouds_voxel_{args.voxel_size:.2f}m")
    os.makedirs(voxel_folder, exist_ok=True)

    kiss = KissICP(KISSConfig(data=DataConfig(max_range=args.max_range, min_range=args.min_range),
                              mapping=MappingConfig(voxel_size=args.kiss_voxel_size)))
    rows = []
    point_counts = []

    with Reader(Path(args.bag_folder)) as reader:
        connections = [c for c in reader.connections if c.topic == args.lidar_topic]
        if not connections:
            raise SystemExit(f"{args.lidar_topic} not in bag. Topics:\n  "
                             + "\n  ".join(sorted(c.topic for c in reader.connections)))
        total = sum(c.msgcount for c in connections)
        if args.max_scans:
            total = min(total, args.max_scans)

        for connection, _, raw in reader.messages(connections=connections):
            message = typestore.deserialize_cdr(raw, connection.msgtype)
            stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            xyz, t = decode_cloud(message)

            kiss.register_frame(xyz, t)
            pose = kiss.last_pose
            qx, qy, qz, qw = matrix_to_quaternion(pose[:3, :3])

            keep = np.linalg.norm(xyz, axis=1) > 0.1
            points = xyz[keep] * (FLIP_ABOUT_X if args.flip else 1.0)
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            cloud = cloud.voxel_down_sample(args.voxel_size)
            name = f"cloud_{stamp_ns}"
            o3d.io.write_point_cloud(os.path.join(voxel_folder, name + ".pcd"), cloud)

            point_counts.append(len(cloud.points))
            rows.append({"individual_cloud": name, "timestamp": stamp_ns / 1e9,
                         "x": pose[0, 3], "y": pose[1, 3], "z": pose[2, 3],
                         "qx": qx, "qy": qy, "qz": qz, "qw": qw})

            if len(rows) % 200 == 0 or len(rows) == total:
                print(f"{len(rows)}/{total} scans, median {int(np.median(point_counts))} voxel points", flush=True)
            if stop_requested or len(rows) >= total:
                break

    csv_path = os.path.join(args.output_folder, "slam_poses.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    path_length = float(np.linalg.norm(np.diff(pd.DataFrame(rows)[["x", "y", "z"]].values, axis=0), axis=1).sum())
    print(f"Saved {len(rows)} poses to {csv_path} (KISS-ICP path length {path_length:.0f} m)")
    print(f"Voxel points per scan: min {min(point_counts)}, median {int(np.median(point_counts))}, max {max(point_counts)}")


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Extract Warthog LiDAR scans and KISS-ICP poses from a ROS2 bag.")
    parser.add_argument("--bag-folder", required=True, help="Folder holding metadata.yaml and the .mcap")
    parser.add_argument("--output-folder", required=True, help="Site-style folder to create")
    parser.add_argument("--lidar-topic", default=DEFAULT_LIDAR_TOPIC)
    parser.add_argument("--voxel-size", type=float, default=0.10, help="Voxel size of the saved clouds in metres")
    parser.add_argument("--kiss-voxel-size", type=float, default=1.0, help="KISS-ICP map voxel size in metres")
    parser.add_argument("--max-range", type=float, default=100.0)
    parser.add_argument("--min-range", type=float, default=1.0)
    parser.add_argument("--no-flip", dest="flip", action="store_false", help="Keep the clouds in the raw sensor frame")
    parser.add_argument("--max-scans", type=int, default=0, help="Stop after this many scans, 0 means all")
    return parser.parse_args()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, request_stop)
    process(parse_command_line_arguments())
