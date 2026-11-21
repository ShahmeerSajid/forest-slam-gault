"""
Thin a dense site (e.g. the 10 Hz Warthog run) to Oxford-like scan spacing and label it.

The Oxford sites have a scan every ~1.2 m. A 10 Hz robot gives one every ~0.14 m, which makes the
labeler's pair counts explode with near-duplicates. This keeps a scan only once the robot has moved
--step metres since the last kept one, hard-links those clouds into a new site folder (hard links
so a Docker bind mount still resolves them), writes the thinned slam_poses.csv, and then runs the
repo's own labeler (generate_loop_closure_labels.build_labels_for_site) on it.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generate_loop_closure_labels import build_labels_for_site


def subsample_site(site_folder, out_folder, voxel_size, step):
    poses = pd.read_csv(os.path.join(site_folder, "slam_poses.csv"))
    positions = poses[["x", "y", "z"]].values
    kept = [0]
    last = positions[0]
    for i in range(1, len(poses)):
        if np.linalg.norm(positions[i] - last) >= step:
            kept.append(i)
            last = positions[i]
    thinned = poses.iloc[kept].reset_index(drop=True)

    voxel_folder = f"individual_clouds_voxel_{voxel_size:.2f}m"
    os.makedirs(os.path.join(out_folder, voxel_folder), exist_ok=True)
    for name in thinned["individual_cloud"]:
        target = os.path.join(out_folder, voxel_folder, name + ".pcd")
        if not os.path.exists(target):
            os.link(os.path.join(site_folder, voxel_folder, name + ".pcd"), target)
    thinned.to_csv(os.path.join(out_folder, "slam_poses.csv"), index=False)
    print(f"Kept {len(thinned)} of {len(poses)} scans (step >= {step} m)")


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Thin a dense site to Oxford-like spacing and label it.")
    parser.add_argument("--site-folder", required=True)
    parser.add_argument("--out-folder", required=True)
    parser.add_argument("--voxel-size", type=float, default=0.10)
    parser.add_argument("--step", type=float, default=1.2, help="Minimum distance between kept scans in metres")
    parser.add_argument("--distance-threshold", type=float, default=1.5, help="Positive pairs are closer than this")
    parser.add_argument("--min-sequence-gap", type=int, default=50, help="Minimum gap in kept scans for a positive")
    parser.add_argument("--negative-ratio", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_command_line_arguments()
    subsample_site(args.site_folder, args.out_folder, args.voxel_size, args.step)
    build_labels_for_site(args.out_folder, os.path.basename(os.path.normpath(args.out_folder)),
                          args.distance_threshold, args.min_sequence_gap, args.negative_ratio)
