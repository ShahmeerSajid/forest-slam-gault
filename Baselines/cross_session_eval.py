"""
Cross-session place recognition with LoGG3D-Net: one drive is the query set, the other drive the database.

Both sites are Warthog drives over the same route on different days (see Gault Data/gnss_overlap.py). Ground
truth comes from GNSS, not from the SLAM poses: a database scan is a true match for a query if its GNSS position
is within --positive-m metres horizontally. Scans are thinned by KISS-ICP travelled distance to Oxford-like spacing,
which also removes the stationary stretches where the robot sat still.

For every checkpoint the descriptors of all thinned scans are computed once, then both directions (A queries B and
B queries A) are scored with
  Recall@1, Recall@5, Recall@1% : the top retrieved database scans (by cosine distance) contain a true match
  ROC AUC, average precision    : over all query-database pairs, true matches against pairs more than --gray-m away
                                  (pairs in between are ignored, as they are neither clearly the same nor another place)
Queries with no true match in the database (route parts only one day drove) are left out of the recalls.

How to run, inside the container (docker/run.sh), with the two site folders and their gnss_poses.csv in --data-root:
    python3 cross_session_eval.py --data-root /wdata --out runs/cross_session
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from logg3d_baseline import compute_descriptor, load_model

PRETRAINED = "checkpoints/mulran_10cm/2021-09-14_08-59-00_3n24h_MulRan_v10_q29_4s_263039.pth"
FINETUNED = "training/checkpoints/2026-11-20_17-25-25_wytham_lr1e-4_0_epoch{}"


def settings_from_arguments(specs):
    settings = []
    for spec in specs:
        label, path = spec.split("=", 1)
        intensity = 1.0
        if ":" in path:
            path, intensity = path.rsplit(":", 1)
            intensity = float(intensity)
        settings.append((label, path, intensity))
    return settings


def default_settings():
    """(label, checkpoint, intensity constant). 1.0 is the value used in fine-tuning, 0.0 the baseline's default."""
    settings = [("pretrained", PRETRAINED, 1.0)] + [(f"epoch{e}", FINETUNED.format(e), 1.0) for e in range(5)]
    settings += [("pretrained", PRETRAINED, 0.0), ("epoch4", FINETUNED.format(4), 0.0)]
    return settings


def load_site(data_root, site, thin_step):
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


def describe_site(site, model, make_sparse_tensor, intensity, yaw_degrees=0.0):
    cache = {}
    descriptors = [compute_descriptor(name, site["voxel_folder"], model, make_sparse_tensor, 0.10, intensity, cache, yaw_degrees)
                   for name in site["names"]]
    size = next(d.shape[0] for d in descriptors if d is not None)
    matrix = np.stack([d if d is not None else np.zeros(size, dtype=np.float32) for d in descriptors])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def score_direction(query_descriptors, database_descriptors, true_distance, positive_m, gray_m):
    distance = 1.0 - query_descriptors @ database_descriptors.T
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


def per_query_hits(query_descriptors, database_descriptors, true_distance, positive_m):
    """One row per query, ranked as in score_direction: has a true match, top-1 hit, any hit in the top 5, the top-1
    database index and its GNSS distance. Same columns as Shahmeer's per_query_hits.csv, for bootstrap_ci.py."""
    distance = 1.0 - query_descriptors @ database_descriptors.T
    is_match = true_distance <= positive_m
    ranking = np.argsort(distance, axis=1)
    ranked_hits = np.take_along_axis(is_match, ranking, axis=1)
    top1 = ranking[:, 0]
    return {"has_match": is_match.any(axis=1), "hit@1": ranked_hits[:, 0], "hit@5": ranked_hits[:, :5].any(axis=1),
            "top1_index": top1, "top1_gnss_m": true_distance[np.arange(len(top1)), top1]}


def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Cross-session LoGG3D-Net evaluation on two Warthog drives.")
    parser.add_argument("--data-root", required=True, help="Folder with the two site folders")
    parser.add_argument("--sites", nargs=2, default=["warthog_oct21_data", "warthog_nov04_data"])
    parser.add_argument("--repo-folder", default="LoGG3D-Net")
    parser.add_argument("--thin-step", type=float, default=1.2, help="Minimum KISS-ICP distance between kept scans (m)")
    parser.add_argument("--positive-m", type=float, nargs="+", default=[5.0, 3.0])
    parser.add_argument("--gray-m", type=float, default=25.0, help="Pairs farther than this are the negatives")
    parser.add_argument("--checkpoint", action="append", default=None, metavar="LABEL=PATH[:INTENSITY]",
                        help="Score this checkpoint (repeatable) instead of the default list; PATH is relative to the repo folder")
    parser.add_argument("--query-yaw", type=float, nargs="+", default=[0.0],
                        help="Also score with the query scans rotated about z by these angles (degrees); the database stays upright")
    parser.add_argument("--out", default="runs/cross_session")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_command_line_arguments()
    os.makedirs(args.out, exist_ok=True)
    project_root = os.path.dirname(os.path.abspath(__file__))
    repo_folder = os.path.join(project_root, args.repo_folder)

    sites = [load_site(args.data_root, name, args.thin_step) for name in args.sites]
    for name, site in zip(args.sites, sites):
        print(f"{name}: {len(site['names'])} thinned scans")
    true_distance = np.linalg.norm(sites[0]["position"][:, None, :] - sites[1]["position"][None, :, :], axis=2)
    for threshold in args.positive_m:
        print(f"within {threshold} m: {(true_distance <= threshold).any(axis=1).sum()} of {len(sites[0]['names'])} "
              f"{args.sites[0]} scans have a match in {args.sites[1]}, "
              f"{(true_distance <= threshold).any(axis=0).sum()} of {len(sites[1]['names'])} the other way")

    results, hit_tables = [], []
    for label, checkpoint, intensity in (settings_from_arguments(args.checkpoint) if args.checkpoint else default_settings()):
        start = time.time()
        checkpoint_path = checkpoint if os.path.isabs(checkpoint) else os.path.join(repo_folder, checkpoint)
        model, make_sparse_tensor = load_model(repo_folder, checkpoint_path)
        descriptors = [describe_site(site, model, make_sparse_tensor, intensity) for site in sites]
        for yaw in args.query_yaw:
            query_descriptors = descriptors if yaw == 0 else [
                describe_site(site, model, make_sparse_tensor, intensity, yaw) for site in sites]
            for threshold in args.positive_m:
                for direction, (q, d, distance) in {
                    f"{args.sites[0]}->{args.sites[1]}": (0, 1, true_distance),
                    f"{args.sites[1]}->{args.sites[0]}": (1, 0, true_distance.T),
                }.items():
                    row = {"checkpoint": label, "intensity": intensity, "yaw_deg": yaw, "positive_m": threshold,
                           "direction": direction}
                    row.update(score_direction(query_descriptors[q], descriptors[d], distance, threshold, args.gray_m))
                    results.append(row)
                    method = label + (f"@i{intensity:g}" if intensity != 1.0 else "") + (f"@yaw{yaw:g}" if yaw else "")
                    hits = per_query_hits(query_descriptors[q], descriptors[d], distance, threshold)
                    top1_name = sites[d]["names"][hits.pop("top1_index")]
                    hit_tables.append(pd.DataFrame({
                        "method": method, "positive_m": threshold, "direction": direction,
                        "query": sites[q]["names"], "east": sites[q]["position"][:, 0],
                        "north": sites[q]["position"][:, 1], **hits, "top1": top1_name,
                    }))
        print(f"{label} (intensity {intensity}) done in {time.time() - start:.0f} s", flush=True)

    table = pd.DataFrame(results)
    table.to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.concat(hit_tables).to_csv(os.path.join(args.out, "per_query_hits.csv"), index=False)
    with open(os.path.join(args.out, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    for threshold in args.positive_m:
        print(f"\npositive threshold {threshold} m")
        view = table[table["positive_m"] == threshold].drop(columns=["positive_m"])
        print(view.round(3).to_string(index=False))
