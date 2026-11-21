"""
Compare the GNSS tracks of several Warthog bags in one shared local ENU frame.

Reads only the two NavSatFix receivers of each bag (a few thousand small messages), drops fixes with a large
covariance or a zero latitude, and averages the two antennas. The ENU origin is the first valid fix of the
first bag, so all tracks share a frame. Prints, for every pair of bags, how much of one track lies within a
few metres of the other and saves a plot.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

WGS84_A, WGS84_E2 = 6378137.0, 0.00669437999014
TOPICS = ["/w200_0110/sensors/ins_0/gps_0/fix", "/w200_0110/sensors/ins_0/gps_1/fix"]


def read_fixes(bag, topic):
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    rows = []
    with Reader(Path(bag)) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        for connection, timestamp, raw in reader.messages(connections=connections):
            m = typestore.deserialize_cdr(raw, connection.msgtype)
            rows.append((timestamp * 1e-9, m.latitude, m.longitude, m.altitude,
                         max(m.position_covariance[0], m.position_covariance[4])))
    return np.array(rows)


def to_enu(fix, lat0, lon0):
    s = np.sin(np.radians(lat0))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * s * s)
    m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s * s) ** 1.5
    return np.stack([np.radians(fix[:, 2] - lon0) * n * np.cos(np.radians(lat0)),
                     np.radians(fix[:, 1] - lat0) * m], axis=1)


def valid(fix, max_cov):
    return (fix[:, 1] != 0) & (fix[:, 4] < max_cov)


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Compare GNSS tracks of several bags in a shared ENU frame.")
    parser.add_argument("--bags", nargs="+", required=True)
    parser.add_argument("--max-cov", type=float, default=0.25, help="drop fixes with variance above this (m^2)")
    parser.add_argument("--plot", default="gnss_overlap.png")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_command_line_arguments()
    tracks, origin = {}, None
    for bag in args.bags:
        fixes = [read_fixes(bag, topic) for topic in TOPICS]
        keep = [valid(f, args.max_cov) for f in fixes]
        print(f"{Path(bag).name}: fixes kept {keep[0].sum()}/{len(fixes[0])} and {keep[1].sum()}/{len(fixes[1])}")
        first = fixes[0][keep[0]][0]
        origin = origin if origin is not None else (first[1], first[2])
        enu = [to_enu(f[k], *origin) for f, k in zip(fixes, keep)]
        tracks[Path(bag).name] = enu[0] if len(enu[0]) >= len(enu[1]) else enu[1]
        track = tracks[Path(bag).name]
        print(f"  extent x[{track[:,0].min():.0f},{track[:,0].max():.0f}] y[{track[:,1].min():.0f},{track[:,1].max():.0f}] m,"
              f" path {np.linalg.norm(np.diff(track, axis=0), axis=1).sum():.0f} m")

    names = list(tracks)
    for a in names:
        for b in names:
            if a == b:
                continue
            dist = np.array([np.linalg.norm(tracks[b] - p, axis=1).min() for p in tracks[a][::5]])
            frac = {thr: float((dist <= thr).mean()) for thr in (3, 5, 10, 25)}
            print(f"{a} -> {b}: share of {a} within " + ", ".join(f"{t} m: {v:.0%}" for t, v in frac.items()))

    fig, ax = plt.subplots(figsize=(9, 9))
    for name, track in tracks.items():
        ax.plot(track[:, 0], track[:, 1], ".", ms=1.5, label=name)
        ax.plot(*track[0], "o", c="k"); ax.plot(*track[-1], "s", c="k")
    ax.set_aspect("equal"); ax.legend(); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    fig.savefig(args.plot, dpi=110, bbox_inches="tight")
    print("saved", args.plot)
