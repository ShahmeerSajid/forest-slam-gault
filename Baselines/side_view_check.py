"""
Side view check for the trunk extraction check (Task 3).

What this script does, in easy words: the top-down pictures made by
trunk_check.py only show the points that ended up in the 1.0 m to 1.5 m band.
They do not show whether the ground was fitted in the right place. This script
draws a side view of a thin slice of a scan (all points with a y value within a
few metres of --slice-centre-y-m, plotted as x against height z). Move the slice
to look at a feature that sits at another y, for example a straight line at y = -8. Points that the cloth
filter called ground are blue, the points in the 1.0 m to 1.5 m band are red,
and everything else is grey. If the blue points lie along the real ground and
the red points sit about 1 m above them, the ground fit is right. If the blue
points float in the air or the red points sit on the ground itself, it is wrong.

It also prints and saves, for every scan, how far each band point is from its
nearest ground point in the top-down view. The height above ground of a point
is taken from nearby ground points, so if that distance is large the height is
not trustworthy. The numbers are saved in side_view_stats.csv.

It uses the same scan choice, outlier removal and CSF settings as
trunk_check.py, so it must be run from the same folder. Pictures and the table
are saved in runs/trunk_check_side_view/<site name>/.

Example:
    python3 side_view_check.py --site-folder wytham_data_trunk_check --site-name wytham --scan-numbers 3 8
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

from trunk_check import (
    choose_evenly_spaced_scans,
    drop_low_outliers,
    find_ground_indices,
    height_above_local_ground,
    load_poses,
)


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Side view check of the ground fit and the height band")
    parser.add_argument("--site-folder", required=True, help="Folder with individual_clouds_voxel_0.10m and a poses csv")
    parser.add_argument("--site-name", required=True, help="Name used for the output folder")
    parser.add_argument("--scan-numbers", type=int, nargs="+", default=None, help="Which of the chosen scans to draw, counted from 1 (default: all)")
    parser.add_argument("--num-scans", type=int, default=10, help="Number of scans chosen along the route")
    parser.add_argument("--out", default="runs/trunk_check_side_view", help="Folder where the results are saved")
    parser.add_argument("--slice-centre-y-m", type=float, default=0.0, help="y value at the middle of the slice that is drawn in the side view")
    parser.add_argument("--slice-half-width-m", type=float, default=3.0, help="Points within this distance of the slice centre in y are drawn in the side view")
    parser.add_argument("--band-low-m", type=float, default=1.0, help="Lower edge of the height band above the ground")
    parser.add_argument("--band-high-m", type=float, default=1.5, help="Upper edge of the height band above the ground")
    parser.add_argument("--low-outlier-margin-m", type=float, default=1.0, help="Same outlier removal as trunk_check.py")
    parser.add_argument("--cloth-resolution-m", type=float, default=1.0, help="CSF cloth grid size in metres")
    parser.add_argument("--cloth-rigidness", type=int, default=2, help="CSF cloth rigidness")
    parser.add_argument("--ground-threshold-m", type=float, default=0.5, help="CSF distance from the cloth below which a point is ground")
    parser.add_argument("--ground-neighbours", type=int, default=5, help="Number of nearby ground points whose median height is the local ground")
    return parser.parse_args()


def save_side_view(points, ground_mask, band_mask, slice_centre_y_m, slice_half_width_m, title, picture_path):
    in_slice = np.abs(points[:, 1] - slice_centre_y_m) < slice_half_width_m
    other_mask = in_slice & ~ground_mask & ~band_mask
    ground_in_slice = in_slice & ground_mask
    band_in_slice = in_slice & band_mask

    figure, axis = plt.subplots(figsize=(13, 6))
    axis.scatter(points[other_mask, 0], points[other_mask, 2], s=2, c="0.7", label="other points")
    axis.scatter(points[ground_in_slice, 0], points[ground_in_slice, 2], s=3, c="tab:blue", label="ground (CSF)")
    axis.scatter(points[band_in_slice, 0], points[band_in_slice, 2], s=4, c="tab:red", label="1.0 to 1.5 m band")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("height z (m)")
    axis.set_title(title)
    axis.legend(loc="upper right", markerscale=3)
    axis.set_aspect("equal", adjustable="datalim")
    figure.tight_layout()
    figure.savefig(picture_path, dpi=110)
    plt.close(figure)


def main():
    args = parse_command_line_arguments()
    clouds_folder = os.path.join(args.site_folder, "individual_clouds_voxel_0.10m")
    output_folder = os.path.join(args.out, args.site_name)
    os.makedirs(output_folder, exist_ok=True)

    poses = load_poses(args.site_folder)
    chosen_scans = choose_evenly_spaced_scans(poses, args.num_scans)

    rows = []
    for scan_number, (_, scan_row) in enumerate(chosen_scans.iterrows(), start=1):
        if args.scan_numbers is not None and scan_number not in args.scan_numbers:
            continue
        scan_name = scan_row["individual_cloud"]
        cloud = o3d.io.read_point_cloud(os.path.join(clouds_folder, scan_name + ".pcd"))
        points = drop_low_outliers(np.asarray(cloud.points), args.low_outlier_margin_m)

        ground_indices = find_ground_indices(points, args)
        height = height_above_local_ground(points, ground_indices, args.ground_neighbours)
        band_mask = (height >= args.band_low_m) & (height <= args.band_high_m)
        ground_mask = np.zeros(len(points), dtype=bool)
        ground_mask[ground_indices] = True

        ground_tree = cKDTree(points[ground_indices, :2])
        distance_to_ground, _ = ground_tree.query(points[band_mask, :2])
        if len(distance_to_ground) == 0:
            median_distance = float("nan")
            share_far = float("nan")
        else:
            median_distance = float(np.median(distance_to_ground))
            share_far = float(np.mean(distance_to_ground > 3.0))

        title = "{} scan {} | ground {} | band {} | median distance band to ground {:.1f} m".format(
            args.site_name, scan_number, len(ground_indices), int(band_mask.sum()), median_distance
        )
        picture_name = "side_view_scan_{:02d}_y{:g}.png".format(scan_number, args.slice_centre_y_m)
        title = title + " | slice y = {:g} m +/- {:g} m".format(args.slice_centre_y_m, args.slice_half_width_m)
        save_side_view(
            points, ground_mask, band_mask, args.slice_centre_y_m, args.slice_half_width_m, title,
            os.path.join(output_folder, picture_name),
        )

        rows.append(
            {
                "scan_number": scan_number,
                "individual_cloud": scan_name,
                "num_ground_points": len(ground_indices),
                "num_band_points": int(band_mask.sum()),
                "median_band_to_ground_distance_m": round(median_distance, 2),
                "share_band_points_with_ground_farther_than_3m": round(share_far, 2),
            }
        )
        print(
            "RESULT scan {:2d} | ground {:6d} | band {:5d} | median band-to-ground distance {:5.1f} m | share farther than 3 m {:.2f}".format(
                scan_number, len(ground_indices), int(band_mask.sum()), median_distance, share_far
            )
        )

    pd.DataFrame(rows).to_csv(os.path.join(output_folder, "side_view_stats.csv"), index=False)
    print("RESULT saved pictures and side_view_stats.csv in", output_folder)


if __name__ == "__main__":
    main()
