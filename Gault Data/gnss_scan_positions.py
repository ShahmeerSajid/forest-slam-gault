"""
GNSS position of every LiDAR scan of a processed Warthog site, in a local ENU frame shared across bags.

Reads the two NavSatFix receivers of the bag, keeps fixes with a small covariance, averages the two antennas
(cancels the antenna offset) and linearly interpolates the track to each scan's header stamp, taken from the
site's slam_poses.csv. The ENU origin is given with --origin-lat/--origin-lon so that several bags land in the
same frame; if omitted it is the first valid fix, and it is printed so it can be reused for the next bag.
Writes <site>/gnss_poses.csv: individual_cloud,timestamp,east,north,up,valid
(valid is 0 for scans outside the time span of the fixes, where the track is not interpolated but held).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

WGS84_A, WGS84_E2 = 6378137.0, 0.00669437999014
TOPICS = ["/w200_0110/sensors/ins_0/gps_0/fix", "/w200_0110/sensors/ins_0/gps_1/fix"]


def read_fixes(bag, topic, max_cov):
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    rows = []
    with Reader(Path(bag)) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        for connection, _, raw in reader.messages(connections=connections):
            m = typestore.deserialize_cdr(raw, connection.msgtype)
            cov = max(m.position_covariance[0], m.position_covariance[4])
            if m.latitude != 0 and cov < max_cov:
                rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.latitude, m.longitude, m.altitude))
    return np.array(rows)


def to_enu(fix, lat0, lon0, h0):
    s = np.sin(np.radians(lat0))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * s * s)
    m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s * s) ** 1.5
    return np.stack([np.radians(fix[:, 2] - lon0) * n * np.cos(np.radians(lat0)),
                     np.radians(fix[:, 1] - lat0) * m, fix[:, 3] - h0], axis=1)


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Write per-scan GNSS ENU positions for a processed Warthog site.")
    parser.add_argument("--bag-folder", required=True)
    parser.add_argument("--site-folder", required=True, help="Folder with slam_poses.csv from process_warthog_lidar.py")
    parser.add_argument("--origin-lat", type=float, default=None)
    parser.add_argument("--origin-lon", type=float, default=None)
    parser.add_argument("--origin-alt", type=float, default=0.0)
    parser.add_argument("--max-cov", type=float, default=0.25, help="drop fixes with variance above this (m^2)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_command_line_arguments()
    fixes = [read_fixes(args.bag_folder, topic, args.max_cov) for topic in TOPICS]
    if args.origin_lat is None:
        args.origin_lat, args.origin_lon, args.origin_alt = fixes[0][0, 1], fixes[0][0, 2], fixes[0][0, 3]
    print(f"origin lat {args.origin_lat:.8f} lon {args.origin_lon:.8f} alt {args.origin_alt:.3f}")
    tracks = [(f[:, 0], to_enu(f, args.origin_lat, args.origin_lon, args.origin_alt)) for f in fixes]

    poses = pd.read_csv(os.path.join(args.site_folder, "slam_poses.csv"))
    t = poses["timestamp"].values
    per_antenna = [np.stack([np.interp(t, ts, enu[:, k]) for k in range(3)], axis=1) for ts, enu in tracks]
    position = (per_antenna[0] + per_antenna[1]) / 2
    span_start = max(ts[0] for ts, _ in tracks)
    span_end = min(ts[-1] for ts, _ in tracks)
    valid = ((t >= span_start) & (t <= span_end)).astype(int)
    out = pd.DataFrame({"individual_cloud": poses["individual_cloud"], "timestamp": t,
                        "east": position[:, 0], "north": position[:, 1], "up": position[:, 2], "valid": valid})
    out.to_csv(os.path.join(args.site_folder, "gnss_poses.csv"), index=False)
    antenna_gap = np.linalg.norm(per_antenna[0][:, :2] - per_antenna[1][:, :2], axis=1)
    print(f"{len(out)} scans, {valid.sum()} inside the fix span; antenna separation median {np.median(antenna_gap):.2f} m, "
          f"p95 {np.percentile(antenna_gap, 95):.2f} m")
