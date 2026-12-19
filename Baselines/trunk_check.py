"""
Trunk extraction check (Task 3).

What this script does, in easy words: for one site (one Warthog drive or the
Oxford Wytham scans) it picks a handful of scans spread evenly along the route.
For each scan it finds the ground with the cloth simulation filter (CSF), works
out how high every point is above the ground that lies beneath it, and keeps
only the points that are 1.0 m to 1.5 m above the ground. At that height the
points are mostly tree trunks, because it is under the branches and above the
low bushes. The kept points are then grouped with DBSCAN (points closer than
about 0.5 m end up in the same group), and every group is one trunk candidate.

Why the height is measured from the fitted ground and not from the sensor: the
two LiDARs sit at different heights on their vehicles and see different amounts
of canopy, and on a slope the sensor height above the ground changes from place
to place. Measuring from the ground we fit gives the same 1.0 m to 1.5 m slice
of the forest for every scan and for both datasets.

Some scans contain a few stray points far below the real ground (probably
reflections or noise). The cloth filter falls onto those points and then finds
almost no ground, so before the ground fit the script drops every point that is
more than 1.0 m below the 5th percentile height of the scan (--low-outlier-margin-m).

The side views showed that many candidates are low vegetation: a shrub has
points at 1.0 m to 1.5 m but nothing much higher, while a trunk is a tall
vertical column. So for every candidate the script also follows the points
within 0.6 m of it upwards from 1.0 m above the ground, and stops at the first
vertical gap larger than 1.0 m (so canopy that floats high above a shrub does
not count). A candidate whose column reaches at least 3.0 m above the ground is
called tall (a likely trunk) and is circled in red, and the others are circled
in orange. The number of tall candidates is saved as num_tall_candidates. A
trunk that is sparsely sampled far from the sensor can have gaps and be called
short, so a tall candidate is likely a trunk but a short one is not certainly
a shrub.

For every chosen scan the script saves one top-down picture with the trunk
candidates circled, and for the whole site it saves a summary table with the
number of trunk candidates per scan. Both go into runs/trunk_check/<site name>/.

The site folder must hold a folder called individual_clouds_voxel_0.10m with the
.pcd scans, and a poses file: scans.csv (Oxford) or slam_poses.csv (Warthog).
The poses file is only used to choose scans that are evenly spread along the
route. If it has a travelled_m column that is used as the distance along the
route, otherwise the distance is added up from the x and y positions.

Example:
    python3 trunk_check.py --site-folder wytham_data_trunk_check --site-name wytham
    python3 trunk_check.py --site-folder /Users/shahmeer/warthog_data/warthog_oct21_sub_data --site-name warthog_oct21
"""

import argparse
import os

import CSF
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Trunk extraction check on evenly spaced scans")
    parser.add_argument("--site-folder", required=True, help="Folder with individual_clouds_voxel_0.10m and a poses csv")
    parser.add_argument("--site-name", required=True, help="Name used for the output folder and the summary table")
    parser.add_argument("--num-scans", type=int, default=10, help="Number of scans to check, spread evenly along the route")
    parser.add_argument("--out", default="runs/trunk_check", help="Folder where the pictures and the summary table are saved")
    parser.add_argument("--band-low-m", type=float, default=1.0, help="Lower edge of the height band above the ground")
    parser.add_argument("--band-high-m", type=float, default=1.5, help="Upper edge of the height band above the ground")
    parser.add_argument("--dbscan-eps-m", type=float, default=0.5, help="DBSCAN radius in metres")
    parser.add_argument("--dbscan-min-points", type=int, default=5, help="Fewest points a group needs to count as a trunk candidate")
    parser.add_argument("--cloth-resolution-m", type=float, default=1.0, help="CSF cloth grid size in metres")
    parser.add_argument("--cloth-rigidness", type=int, default=2, help="CSF cloth rigidness, 1 follows slopes closely and 3 is stiff")
    parser.add_argument("--ground-threshold-m", type=float, default=0.5, help="CSF distance from the cloth below which a point is ground")
    parser.add_argument("--tall-threshold-m", type=float, default=3.0, help="A candidate is tall (a likely trunk) if a point at least this high above the ground lies above it")
    parser.add_argument("--tall-radius-m", type=float, default=0.6, help="Radius around a candidate in which its vertical column is searched")
    parser.add_argument("--tall-max-gap-m", type=float, default=1.0, help="The column stops at the first vertical gap larger than this, so canopy floating above a shrub does not count")
    parser.add_argument("--low-outlier-margin-m", type=float, default=1.0, help="Points lower than the 5th percentile height minus this margin are dropped before CSF")
    parser.add_argument("--ground-neighbours", type=int, default=5, help="Number of nearby ground points whose median height is the local ground")
    return parser.parse_args()


def load_poses(site_folder):
    for file_name in ("scans.csv", "slam_poses.csv"):
        poses_path = os.path.join(site_folder, file_name)
        if os.path.exists(poses_path):
            return pd.read_csv(poses_path)
    raise FileNotFoundError("Neither scans.csv nor slam_poses.csv was found in " + site_folder)


def distance_along_route(poses):
    if "travelled_m" in poses.columns:
        return poses["travelled_m"].to_numpy(dtype=float)
    step_x = np.diff(poses["x"].to_numpy(dtype=float))
    step_y = np.diff(poses["y"].to_numpy(dtype=float))
    step_lengths = np.sqrt(step_x ** 2 + step_y ** 2)
    return np.concatenate([[0.0], np.cumsum(step_lengths)])


def choose_evenly_spaced_scans(poses, num_scans):
    route_distance = distance_along_route(poses)
    target_distances = np.linspace(route_distance[0], route_distance[-1], num_scans)
    chosen_rows = []
    for target_distance in target_distances:
        closest_row = int(np.argmin(np.abs(route_distance - target_distance)))
        if closest_row not in chosen_rows:
            chosen_rows.append(closest_row)
    chosen = poses.iloc[chosen_rows].copy()
    chosen["route_distance_m"] = route_distance[chosen_rows]
    return chosen


def drop_low_outliers(points, margin_m):
    reference_height = np.percentile(points[:, 2], 5)
    keep_mask = points[:, 2] >= reference_height - margin_m
    return points[keep_mask]


def find_ground_indices(points, args):
    cloth_filter = CSF.CSF()
    cloth_filter.params.bSloopSmooth = False
    cloth_filter.params.cloth_resolution = args.cloth_resolution_m
    cloth_filter.params.rigidness = args.cloth_rigidness
    cloth_filter.params.class_threshold = args.ground_threshold_m
    cloth_filter.setPointCloud(points.tolist())
    ground_indices = CSF.VecInt()
    non_ground_indices = CSF.VecInt()
    cloth_filter.do_filtering(ground_indices, non_ground_indices)
    return np.array(ground_indices, dtype=int)


def height_above_local_ground(points, ground_indices, num_neighbours):
    ground_points = points[ground_indices]
    ground_tree = cKDTree(ground_points[:, :2])
    num_neighbours = min(num_neighbours, len(ground_points))
    _, neighbour_indices = ground_tree.query(points[:, :2], k=num_neighbours)
    if num_neighbours == 1:
        neighbour_indices = neighbour_indices[:, None]
    local_ground_height = np.median(ground_points[neighbour_indices, 2], axis=1)
    return points[:, 2] - local_ground_height


def find_trunk_candidates(band_points, args):
    if len(band_points) == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=int)
    clustering = DBSCAN(eps=args.dbscan_eps_m, min_samples=args.dbscan_min_points).fit(band_points[:, :2])
    labels = clustering.labels_
    centres = []
    sizes = []
    for label in sorted(set(labels)):
        if label == -1:
            continue
        members = band_points[labels == label]
        centres.append(members[:, :2].mean(axis=0))
        sizes.append(len(members))
    return np.array(centres).reshape(-1, 2), np.array(sizes, dtype=int)


def top_of_column_above_each_candidate(points, height, centres, radius_m, band_low_m, max_gap_m):
    if len(centres) == 0:
        return np.zeros(0)
    point_tree = cKDTree(points[:, :2])
    tops = np.zeros(len(centres))
    for candidate_number, centre in enumerate(centres):
        neighbour_indices = point_tree.query_ball_point(centre, r=radius_m)
        heights_above_band_start = np.sort(height[neighbour_indices][height[neighbour_indices] >= band_low_m])
        column_top = band_low_m
        for point_height in heights_above_band_start:
            if point_height - column_top > max_gap_m:
                break
            column_top = point_height
        tops[candidate_number] = column_top
    return tops


def save_top_down_plot(band_points, centres, is_tall, title, picture_path):
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(band_points[:, 0], band_points[:, 1], s=2, c="0.4")
    for centre, tall in zip(centres, is_tall):
        circle_colour = "red" if tall else "orange"
        axis.add_patch(plt.Circle((centre[0], centre[1]), 0.8, fill=False, color=circle_colour, linewidth=1.2))
    axis.set_aspect("equal")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(picture_path, dpi=120)
    plt.close(figure)


def main():
    args = parse_command_line_arguments()
    clouds_folder = os.path.join(args.site_folder, "individual_clouds_voxel_0.10m")
    output_folder = os.path.join(args.out, args.site_name)
    os.makedirs(output_folder, exist_ok=True)

    poses = load_poses(args.site_folder)
    chosen_scans = choose_evenly_spaced_scans(poses, args.num_scans)
    print("site", args.site_name, "| scans in poses file", len(poses), "| scans checked", len(chosen_scans))

    summary_rows = []
    for scan_number, (_, scan_row) in enumerate(chosen_scans.iterrows(), start=1):
        scan_name = scan_row["individual_cloud"]
        cloud = o3d.io.read_point_cloud(os.path.join(clouds_folder, scan_name + ".pcd"))
        all_points = np.asarray(cloud.points)
        points = drop_low_outliers(all_points, args.low_outlier_margin_m)

        ground_indices = find_ground_indices(points, args)
        height = height_above_local_ground(points, ground_indices, args.ground_neighbours)
        in_band = (height >= args.band_low_m) & (height <= args.band_high_m)
        band_points = points[in_band]
        centres, cluster_sizes = find_trunk_candidates(band_points, args)
        candidate_tops = top_of_column_above_each_candidate(
            points, height, centres, args.tall_radius_m, args.band_low_m, args.tall_max_gap_m
        )
        is_tall = candidate_tops >= args.tall_threshold_m

        picture_name = "scan_{:02d}_{}.png".format(scan_number, scan_name)
        title = "{} scan {} | {} candidates, {} tall (red), rest short (orange) | route {:.0f} m".format(
            args.site_name, scan_number, len(centres), int(is_tall.sum()), scan_row["route_distance_m"]
        )
        save_top_down_plot(band_points, centres, is_tall, title, os.path.join(output_folder, picture_name))

        summary_rows.append(
            {
                "scan_number": scan_number,
                "individual_cloud": scan_name,
                "route_distance_m": round(float(scan_row["route_distance_m"]), 1),
                "num_points": len(all_points),
                "num_low_outliers_dropped": len(all_points) - len(points),
                "num_ground_points": len(ground_indices),
                "num_band_points": int(in_band.sum()),
                "num_trunk_candidates": len(centres),
                "num_tall_candidates": int(is_tall.sum()),
                "median_candidate_size_points": int(np.median(cluster_sizes)) if len(cluster_sizes) else 0,
            }
        )
        print(
            "scan {:2d} | points {:6d} | ground {:6d} | band {:5d} | trunk candidates {:3d} | tall {:3d}".format(
                scan_number, len(all_points), len(ground_indices), int(in_band.sum()), len(centres), int(is_tall.sum())
            )
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(output_folder, "summary.csv"), index=False)
    print("trunk candidates per scan: mean {:.1f}, min {}, max {}".format(
        summary["num_trunk_candidates"].mean(),
        summary["num_trunk_candidates"].min(),
        summary["num_trunk_candidates"].max(),
    ))
    print("saved pictures and summary.csv in", output_folder)


if __name__ == "__main__":
    main()
