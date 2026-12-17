"""
Cross-Session Scan Context and ICP Baselines
Forest SLAM Project - Warthog Drives

This script scores our two handcrafted methods, Scan Context and Scan
Context followed by ICP, on the same test William used for LoGG3D-Net.
The test uses two drives of the Warthog robot over the same route on
different days. One drive supplies the queries and the other the database,
and for each query the method ranks all database scans from most to least
similar. A database scan counts as a true match when its GNSS position is
within the positive distance of the query, and the metrics are Recall at
1, 5 and 1 percent, ROC AUC and average precision, in both directions. The
metric code is copied unchanged from cross_session_eval.py, so the numbers
can be put in one table with the LoGG3D-Net rows. That file cannot be
imported here, because it loads PyTorch and TorchSparse at the top.

Scan Context gives every scan one picture and compares the pictures of all
query and database scans at every possible rotation. ICP is slow, so it is
run only on the top candidates of Scan Context. For each query, the 10 most
similar database scans according to Scan Context are re-ranked by ICP
fitness, from the best to the worst, and every other database scan follows
in Scan Context order. For this reason, the AUC and average precision of the
ICP rows measure this two-stage method, not ICP alone, and a true match
that Scan Context did not put in the top 10 can never be rescued by ICP.
Ties in ICP fitness are broken by the Scan Context distance.

How to run it, from the Baselines folder, with the data folder holding the
two thinned site folders:
    python3 cross_session_handcrafted.py --data-root /path/to/warthog_data

The run writes results.csv, config.json and per_query_hits.csv into the
output folder. The first has the same columns as runs/cross_session/results.csv
with two more at the end, the second lists every setting used, and the
third has one row per query and is the input of the confidence interval
script.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scan_context_baseline import measure_scan_geometry
from icp_baseline import prepare_scan, find_best_rotation_shift, build_yaw_transform, run_icp_for_pair


def load_site(data_root, site, thin_step):
    """
    This function loads one drive. It reads the KISS-ICP poses and the GNSS
    positions, keeps a scan only when the robot has moved at least the thin
    step since the last kept scan and the GNSS position of the scan is
    valid, and returns the folder of the scans, the names of the kept scans
    and their east and north GNSS positions. It is copied from
    cross_session_eval.py. The data we are given is already thinned, so
    the thin step then keeps almost every scan.
    """
    folder = os.path.join(data_root, site)
    slam = pd.read_csv(os.path.join(folder, "slam_poses.csv"))
    gnss = pd.read_csv(os.path.join(folder, "gnss_poses.csv"))
    xyz = slam[["x", "y", "z"]].values
    kept, last = [], None
    for i in range(len(slam)):
        if gnss["valid"].iloc[i] == 1 and (last is None or np.linalg.norm(xyz[i] - last) >= thin_step):
            kept.append(i)
            last = xyz[i]
    return {
        "voxel_folder": os.path.join(folder, "individual_clouds_voxel_0.10m"),
        "names": slam["individual_cloud"].values[kept],
        "position": gnss[["east", "north"]].values[kept],
    }


def score_direction(query_descriptors, database_descriptors, true_distance, positive_m, gray_m):
    """
    This function scores one direction of the test and is copied unchanged
    from cross_session_eval.py. Its first two inputs are the query and
    database descriptors of the LoGG3D-Net version, and here a ready-made
    distance matrix is passed instead: query_descriptors is the full matrix
    of distances between every query and every database scan, and
    database_descriptors is not used. It ranks the database scans for every
    query, and reports Recall at 1, 5 and 1 percent over the queries that
    have a true match, the chance level of Recall at 1, the ROC AUC and the
    average precision. Pairs between the positive and the gray distance are
    left out of the AUC and average precision.
    """
    distance = query_descriptors
    is_match = true_distance <= positive_m
    has_match = is_match.any(axis=1)
    ranking = np.argsort(distance, axis=1)
    top_k = max(1, int(np.ceil(0.01 * distance.shape[1])))
    hit = np.take_along_axis(is_match, ranking, axis=1)[has_match]
    keep = (true_distance <= positive_m) | (true_distance > gray_m)
    labels, scores = is_match[keep], -distance[keep]
    return {
        "queries_with_match": int(has_match.sum()),
        "queries": int(len(has_match)),
        "recall@1": float(hit[:, 0].mean()),
        "recall@5": float(hit[:, :5].any(axis=1).mean()),
        f"recall@1%({top_k})": float(hit[:, :top_k].any(axis=1).mean()),
        "chance_recall@1": float((is_match.sum(axis=1)[has_match] / is_match.shape[1]).mean()),
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def top_one_details(distance, true_distance, shift_matrix, database_names, num_sectors):
    """
    This function describes the best-ranked database scan of every query,
    using the same ranking as per_query_hits. It returns the name of that
    scan, its distance to the query in meters from the same true distance
    matrix that the labels come from, and the rotation that Scan Context
    found for that pair, turned from sectors into degrees. These columns
    let anyone look at the misses one by one.
    """
    top_one = np.argsort(distance, axis=1)[:, 0]
    rows = np.arange(len(distance))
    return {
        "top1": np.array(database_names)[top_one],
        "top1_gnss_m": true_distance[rows, top_one],
        "top1_rotation_deg": shift_matrix[rows, top_one] * 360.0 / num_sectors,
    }


def per_query_hits(distance, true_distance, positive_m):
    """
    This function records, for every query, whether its best-ranked database
    scan is a true match and whether any of its five best-ranked scans is,
    using the same ranking and the same definition of a true match as
    score_direction. It returns two true or false arrays with one entry per
    query, plus the array that says whether the query has any true match at
    all. Queries with no true match are not counted by the recalls, and the
    confidence interval script has to leave them out in the same way.
    """
    is_match = true_distance <= positive_m
    ranking = np.argsort(distance, axis=1)
    ranked_hits = np.take_along_axis(is_match, ranking, axis=1)
    return is_match.any(axis=1), ranked_hits[:, 0], ranked_hits[:, :5].any(axis=1)


def all_pairs_scan_context(query_descriptors, database_descriptors):
    """
    This function computes the Scan Context distance and the best rotation
    for every query and database pair at once. The one-pair function of
    scan_context_baseline.py turns one picture through every rotation and
    keeps the lowest column-wise cosine distance, and doing this in a loop
    for over a million pairs would take hours. Here, for each rotation, the
    cosine similarities of all the columns of all pairs are added up with
    two matrix products, one for the sums of the cosines and one for the
    count of columns that have something in both pictures, which gives the
    same numbers as the one-pair function. It returns the matrix of the
    distances and the matrix of the rotations in sectors that gave each of
    them. The rotation is the first one with the lowest distance, as in
    find_best_rotation_shift, and the distance is never larger than 1, as in
    scan_context_distance. The function was checked against the one-pair
    functions scan_context_distance and find_best_rotation_shift on 300
    random pairs: the largest difference in distance was 1.8e-7, and all
    300 pairs picked the same rotation.
    """
    stack_q = np.stack(query_descriptors).astype(np.float32)
    stack_d = np.stack(database_descriptors).astype(np.float32)
    num_sectors = stack_q.shape[2]

    norms_q = np.linalg.norm(stack_q, axis=1)
    norms_d = np.linalg.norm(stack_d, axis=1)
    unit_q = (stack_q / np.where(norms_q == 0, 1.0, norms_q)[:, None, :]).reshape(len(stack_q), -1)
    unit_d = stack_d / np.where(norms_d == 0, 1.0, norms_d)[:, None, :]
    usable_q = (norms_q > 0).astype(np.float32)
    usable_d = (norms_d > 0).astype(np.float32)

    lowest = np.full((len(stack_q), len(stack_d)), np.inf, dtype=np.float32)
    best_shift = np.zeros(lowest.shape, dtype=np.int16)
    for shift in range(num_sectors):
        rolled_unit_d = np.roll(unit_d, shift, axis=2).reshape(len(stack_d), -1)
        rolled_usable_d = np.roll(usable_d, shift, axis=1)
        cosine_sum = unit_q @ rolled_unit_d.T
        column_count = usable_q @ rolled_usable_d.T
        distance = np.where(column_count > 0, 1.0 - cosine_sum / np.maximum(column_count, 1.0), 1.0)
        better = distance < lowest
        lowest = np.where(better, distance, lowest)
        best_shift = np.where(better, shift, best_shift)
    return np.minimum(lowest, 1.0), best_shift


def rerank_top_candidates_with_icp(scan_context_matrix, shift_matrix, query_scans, database_scans,
                                   top_k, max_correspondence_distance, num_sectors):
    """
    This function builds the distance matrix of the two-stage method. For
    every query it takes the top candidates of Scan Context, runs ICP between
    the query and each candidate from the Scan Context rotation, and uses
    one minus the ICP fitness as their distance, with a tiny part of the
    Scan Context distance added, only to break ties. Every other database
    scan gets two plus its Scan Context distance, so it always ranks after
    the candidates, in Scan Context order. The source and target follow
    icp_baseline.py, where the second scan of a pair is moved onto the first,
    so the candidate is moved onto the query. It prints its progress, because
    this is the slow part.
    """
    combined = 2.0 + scan_context_matrix.astype(np.float64)
    start_time = time.time()
    for query_index in range(len(query_scans)):
        candidates = np.argsort(scan_context_matrix[query_index])[:top_k]
        for candidate in candidates:
            starting_transform = build_yaw_transform(int(shift_matrix[query_index, candidate]), num_sectors)
            fitness = run_icp_for_pair(
                database_scans[candidate]["cloud"], query_scans[query_index]["cloud"],
                starting_transform, max_correspondence_distance,
            )
            combined[query_index, candidate] = (1.0 - fitness) + 1e-6 * float(scan_context_matrix[query_index, candidate])
        if (query_index + 1) % 100 == 0 or query_index + 1 == len(query_scans):
            print(f"    ICP re-ranked {query_index + 1}/{len(query_scans)} queries "
                  f"({time.time() - start_time:.0f} s)", flush=True)
    return combined


def check_against_reference(args, sites, true_distance):
    """
    This function compares our labels with the ones William's LoGG3D-Net
    results were scored with. If his results file is found, it checks that
    the number of queries in each direction, and the number of queries that
    have a true match at 5 m, are the same as ours. If they are, the two
    drives were loaded in the same order with the same labels, which is the
    best check we have that the rows of our table and his describe the same
    test. A difference is printed as a warning and does not stop the run.
    """
    reference_path = os.path.join(args.reference_results)
    if not os.path.isfile(reference_path):
        print("No reference results file found, so the label check was skipped.")
        return
    reference = pd.read_csv(reference_path)
    reference = reference[reference["positive_m"] == 5.0].drop_duplicates("direction")
    ours = [(len(sites[0]["names"]), int((true_distance <= 5.0).any(axis=1).sum())),
            (len(sites[1]["names"]), int((true_distance <= 5.0).any(axis=0).sum()))]
    for (queries, with_match), (_, row) in zip(ours, reference.iterrows()):
        same = int(row["queries"]) == queries and int(row["queries_with_match"]) == with_match
        print(f"  label check, {row['direction']}: ours {queries}/{with_match}, "
              f"William's {int(row['queries'])}/{int(row['queries_with_match'])}"
              f"{'' if same else '   <-- DIFFERENT, check the thinning and the row order'}")


def parse_command_line_arguments():
    """
    This function reads the settings of the run. The defaults are the ones
    used for our Oxford baselines, which are 20 rings, 60 sectors, 0.10 m
    voxel scans, and ICP on scans thinned to 0.5 m voxels with a maximum
    correspondence distance of 0.75 m, which is the value icp_baseline.py
    had as its placeholder, because we never ran its sensitivity test. The
    maximum radius and floor height of Scan Context are measured from
    the Warthog scans, the same way as for Oxford, unless given here. The
    thin step, the positive distances, the gray distance and the output
    folder follow cross_session_eval.py.
    """
    parser = argparse.ArgumentParser(description="Scan Context and ICP on the cross-session Warthog test.")
    parser.add_argument("--data-root", required=True, help="Folder with the two site folders.")
    parser.add_argument("--sites", nargs=2, default=["warthog_oct21_sub_data", "warthog_nov04_sub_data"])
    parser.add_argument("--thin-step", type=float, default=1.2, help="Minimum KISS-ICP distance between kept scans (m).")
    parser.add_argument("--positive-m", type=float, nargs="+", default=[5.0, 3.0])
    parser.add_argument("--gray-m", type=float, default=25.0, help="Pairs farther than this are the negatives.")
    parser.add_argument("--num-rings", type=int, default=20)
    parser.add_argument("--num-sectors", type=int, default=60)
    parser.add_argument("--voxel-size", type=float, default=0.10)
    parser.add_argument("--icp-voxel-size", type=float, default=0.5)
    parser.add_argument("--icp-max-distance", type=float, default=0.75, help="ICP maximum correspondence distance (m).")
    parser.add_argument("--top-k", type=int, default=10, help="Scan Context candidates that ICP re-ranks.")
    parser.add_argument("--geometry-scans", type=int, default=20, help="Scans per drive to measure the radius and floor.")
    parser.add_argument("--max-radius", type=float, default=None, help="Override the measured Scan Context radius (m).")
    parser.add_argument("--floor-height", type=float, default=None, help="Override the measured floor height (m).")
    parser.add_argument("--reference-results", default="runs/cross_session/results.csv",
                        help="William's LoGG3D-Net results, only used to check the labels.")
    parser.add_argument("--out", default="runs/cross_session_handcrafted")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_command_line_arguments()
    os.makedirs(args.out, exist_ok=True)

    sites = [load_site(args.data_root, name, args.thin_step) for name in args.sites]
    for name, site in zip(args.sites, sites):
        print(f"{name}: {len(site['names'])} scans")
    true_distance = np.linalg.norm(sites[0]["position"][:, None, :] - sites[1]["position"][None, :, :], axis=2)
    check_against_reference(args, sites, true_distance)

    if args.max_radius is None or args.floor_height is None:
        print("Measuring the Scan Context radius and floor height from the Warthog scans:")
        site_folders = {name: os.path.join(args.data_root, name) for name in args.sites}
        measured_radius, measured_floor = measure_scan_geometry(site_folders, args.voxel_size, args.geometry_scans)
    max_radius = args.max_radius if args.max_radius is not None else measured_radius
    floor_height = args.floor_height if args.floor_height is not None else measured_floor

    scans = []
    for site in sites:
        remembered = {}
        start_time = time.time()
        for scan_name in site["names"]:
            prepare_scan(scan_name, site["voxel_folder"], remembered, args.num_rings, args.num_sectors,
                         max_radius, floor_height, args.icp_voxel_size)
        scans.append([remembered[name] for name in site["names"]])
        print(f"  prepared {len(scans[-1])} scans in {time.time() - start_time:.0f} s", flush=True)

    results, hit_tables = [], []
    for direction_index, (query_index, database_index) in enumerate([(0, 1), (1, 0)]):
        direction = f"{args.sites[query_index]}->{args.sites[database_index]}"
        distance_true = true_distance if direction_index == 0 else true_distance.T

        print(f"\n{direction}: Scan Context on all pairs", flush=True)
        start_time = time.time()
        scan_context_matrix, shift_matrix = all_pairs_scan_context(
            [scan["descriptor"] for scan in scans[query_index]],
            [scan["descriptor"] for scan in scans[database_index]],
        )
        print(f"  done in {time.time() - start_time:.0f} s", flush=True)

        print(f"{direction}: ICP on the top {args.top_k} candidates of every query", flush=True)
        icp_matrix = rerank_top_candidates_with_icp(
            scan_context_matrix, shift_matrix, scans[query_index], scans[database_index],
            args.top_k, args.icp_max_distance, args.num_sectors,
        )

        for method, matrix in [("scan_context", scan_context_matrix), (f"scan_context+icp_top{args.top_k}", icp_matrix)]:
            for threshold in args.positive_m:
                row = {"checkpoint": method, "intensity": "", "positive_m": threshold, "direction": direction}
                row.update(score_direction(matrix, None, distance_true, threshold, args.gray_m))
                row["icp_max_distance"] = args.icp_max_distance if "icp" in method else ""
                row["icp_top_k"] = args.top_k if "icp" in method else ""
                results.append(row)

                has_match, hit_one, hit_five = per_query_hits(matrix, distance_true, threshold)
                hit_tables.append(pd.DataFrame({
                    "method": method, "positive_m": threshold, "direction": direction,
                    "query": sites[query_index]["names"],
                    "east": sites[query_index]["position"][:, 0], "north": sites[query_index]["position"][:, 1],
                    "has_match": has_match, "hit@1": hit_one, "hit@5": hit_five,
                    **top_one_details(matrix, distance_true, shift_matrix, sites[database_index]["names"], args.num_sectors),
                }))

    table = pd.DataFrame(results)
    table.to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.concat(hit_tables).to_csv(os.path.join(args.out, "per_query_hits.csv"), index=False)
    config = vars(args).copy()
    config.update({"max_radius_used": max_radius, "floor_height_used": floor_height})
    with open(os.path.join(args.out, "config.json"), "w") as config_file:
        json.dump(config, config_file, indent=2)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    for threshold in args.positive_m:
        print(f"\npositive threshold {threshold} m")
        view = table[table["positive_m"] == threshold].drop(columns=["positive_m", "intensity"])
        if "checkpoint" in view.columns:
            mixed_scale = [name for name in view.columns if name in ("auc", "ap") or name.startswith("recall@1%")]
            view.loc[view["checkpoint"].str.contains("icp"), mixed_scale] = float("nan")
        print(view.round(3).to_string(index=False))
