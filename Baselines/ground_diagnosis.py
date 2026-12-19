"""
Ground fit diagnosis for the trunk extraction check (Task 3).

What this script does, in easy words: in the trunk check, the ground filter
(CSF) found almost no ground points in some scans, and then the 1.0 m to 1.5 m
band above the ground came out almost empty. This script helps to find out why.
For every chosen scan it prints and saves four things. The first is how many
points CSF called ground. The second is how low the lowest points of the scan
are (the 1st and 5th percentile of the height z) next to the median height of
the points CSF called ground, which shows whether CSF put the ground too high.
The third is the tilt of a flat plane fitted to the lowest 15 percent of the
points. If that plane is far from level, the sensor was tilted when the scan was
taken, so "up" in the scan is not really up. The fourth is how many of the
lowest points sit on that plane.

It uses the same scan choice and the same CSF settings as trunk_check.py, so it
must be run from the same folder. The results are saved in
runs/trunk_check/<site name>/ground_diagnosis.csv.

Example:
    python3 ground_diagnosis.py --site-folder wytham_data_trunk_check --site-name wytham
"""

import argparse
import os

import numpy as np
import open3d as o3d
import pandas as pd

from trunk_check import choose_evenly_spaced_scans, find_ground_indices, load_poses


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Diagnose the ground fit of the trunk check")
    parser.add_argument("--site-folder", required=True, help="Folder with individual_clouds_voxel_0.10m and a poses csv")
    parser.add_argument("--site-name", required=True, help="Name used for the output folder")
    parser.add_argument("--num-scans", type=int, default=10, help="Number of scans to check, spread evenly along the route")
    parser.add_argument("--out", default="runs/trunk_check", help="Folder where the results are saved")
    parser.add_argument("--cloth-resolution-m", type=float, default=1.0, help="CSF cloth grid size in metres")
    parser.add_argument("--cloth-rigidness", type=int, default=2, help="CSF cloth rigidness")
    parser.add_argument("--ground-threshold-m", type=float, default=0.5, help="CSF distance from the cloth below which a point is ground")
    parser.add_argument("--lowest-fraction", type=float, default=0.15, help="Share of the lowest points used to fit the plane")
    parser.add_argument("--plane-threshold-m", type=float, default=0.3, help="Distance from the plane within which a point counts as on the plane")
    return parser.parse_args()


def fit_plane_to_lowest_points(points, lowest_fraction, plane_threshold_m):
    height_limit = np.percentile(points[:, 2], 100.0 * lowest_fraction)
    lowest_points = points[points[:, 2] < height_limit]
    lowest_cloud = o3d.geometry.PointCloud()
    lowest_cloud.points = o3d.utility.Vector3dVector(lowest_points)
    plane, inlier_indices = lowest_cloud.segment_plane(plane_threshold_m, 3, 1000)
    normal_length = np.linalg.norm(plane[:3])
    tilt_degrees = np.degrees(np.arccos(abs(plane[2]) / normal_length))
    return tilt_degrees, len(inlier_indices), len(lowest_points)


def main():
    args = parse_command_line_arguments()
    clouds_folder = os.path.join(args.site_folder, "individual_clouds_voxel_0.10m")
    output_folder = os.path.join(args.out, args.site_name)
    os.makedirs(output_folder, exist_ok=True)

    poses = load_poses(args.site_folder)
    chosen_scans = choose_evenly_spaced_scans(poses, args.num_scans)

    rows = []
    for scan_number, (_, scan_row) in enumerate(chosen_scans.iterrows(), start=1):
        scan_name = scan_row["individual_cloud"]
        cloud = o3d.io.read_point_cloud(os.path.join(clouds_folder, scan_name + ".pcd"))
        points = np.asarray(cloud.points)

        ground_indices = find_ground_indices(points, args)
        tilt_degrees, plane_inliers, lowest_count = fit_plane_to_lowest_points(
            points, args.lowest_fraction, args.plane_threshold_m
        )

        row = {
            "scan_number": scan_number,
            "individual_cloud": scan_name,
            "num_points": len(points),
            "num_ground_points": len(ground_indices),
            "z_percentile_1": round(float(np.percentile(points[:, 2], 1)), 2),
            "z_percentile_5": round(float(np.percentile(points[:, 2], 5)), 2),
            "ground_median_z": round(float(np.median(points[ground_indices, 2])), 2) if len(ground_indices) else None,
            "plane_tilt_degrees": round(float(tilt_degrees), 1),
            "plane_inliers": plane_inliers,
            "lowest_points_used": lowest_count,
        }
        rows.append(row)
        print(
            "RESULT scan {:2d} | ground {:6d} | z 1% {:6.2f} | z 5% {:6.2f} | ground median z {} | plane tilt {:5.1f} deg | on plane {}/{}".format(
                scan_number,
                row["num_ground_points"],
                row["z_percentile_1"],
                row["z_percentile_5"],
                row["ground_median_z"],
                row["plane_tilt_degrees"],
                plane_inliers,
                lowest_count,
            )
        )

    pd.DataFrame(rows).to_csv(os.path.join(output_folder, "ground_diagnosis.csv"), index=False)
    print("RESULT saved", os.path.join(output_folder, "ground_diagnosis.csv"))


if __name__ == "__main__":
    main()
