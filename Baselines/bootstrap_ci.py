"""
Block Bootstrap Confidence Intervals for Recall at 1
Forest SLAM Project - Warthog Drives

This script puts error bars on the Recall at 1 numbers of the cross-session
test. A single recall such as 0.958 comes from about a thousand queries, and
a different set of queries would give a slightly different number. The
script estimates how much, by resampling the queries many times and
recomputing the recall each time. The middle 95 percent of those recomputed
values is the confidence interval, from the 2.5th to the 97.5th percentile.

Neighbouring scans are only about 1.2 m apart and look almost the same, so
their hits and misses are not independent, and resampling single queries
would give an interval that is too narrow. For this reason the queries of
each drive are first cut into blocks of 50 m of route, in the order the
robot drove them, and whole blocks are resampled with replacement. The same
resampled blocks are used for every method of a run, so the script can also
report the paired difference between a method and the reference method, for
example Scan Context with ICP minus Scan Context alone. If the interval of
that difference contains zero, the two methods cannot be told apart on this
test.

The input is the per_query_hits.csv written by cross_session_handcrafted.py,
and any other file with the same columns (method, positive_m, direction,
query, east, north, has_match, hit@1, hit@5), such as the per-query results
of LoGG3D-Net. Queries with no true match are left out, in the same way as
in the recall numbers of results.csv. The file must keep the queries in
the order of the drive.

How to run it, from the Baselines folder:
    python3 bootstrap_ci.py --hits runs/cross_session_handcrafted/per_query_hits.csv

The run writes ci.csv, ci_differences.csv and config.json into the output
folder.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def assign_route_blocks(east, north, block_length):
    """
    This function cuts one drive into blocks of route. It adds up the
    straight-line distance between every query and the next one, in the
    order given, which is the distance travelled along the route so far, and
    gives every query the number of the block it falls in, where each block
    covers block_length metres. It returns one block number per query,
    starting at zero.
    """
    steps = np.hypot(np.diff(east), np.diff(north))
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    return (travelled // block_length).astype(int)


def sum_per_block(values, block_ids, num_blocks):
    """
    This function adds up a value over the queries of every block. It takes
    one number per query and the block number of each query, and returns one
    total per block, which the bootstrap needs because it resamples blocks
    and not single queries.
    """
    return np.bincount(block_ids, weights=values.astype(float), minlength=num_blocks)


def bootstrap_recalls(hit_sums, query_counts, draws):
    """
    This function recomputes the recall once for every resample. Each row of
    draws lists the blocks picked for one resample. For that row it adds up
    the hits and the queries of the picked blocks, and divides the first by
    the second. It returns one recall per resample, and a resample whose
    picked blocks hold no query gives nan.
    """
    hits = hit_sums[draws].sum(axis=1)
    counts = query_counts[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return hits / counts


def interval(values):
    """
    This function returns the lower and upper end of the confidence
    interval, the 2.5th and the 97.5th percentile of the resampled values,
    ignoring any nan.
    """
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def load_hits(path):
    """
    This function reads one per_query_hits.csv and checks that it has the
    columns the script needs. It also turns the true or false columns into
    real booleans, in case the file stored them as text.
    """
    table = pd.read_csv(path)
    needed = ["method", "positive_m", "direction", "query", "east", "north", "has_match", "hit@1", "hit@5"]
    missing = [name for name in needed if name not in table.columns]
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    for name in ["has_match", "hit@1", "hit@5"]:
        table[name] = table[name].astype(str).str.lower().isin(["true", "1", "1.0"])
    return table


def run_group(group_tables, metric, args):
    """
    This function runs the bootstrap for one drive direction at one
    positive distance. group_tables maps each method name to its rows. The
    blocks are made once from the positions of the queries, and the same
    resampled blocks are used for all methods. It returns the rows for the
    interval of every method, and the rows for the paired difference
    between every other method and the reference method.
    """
    first = next(iter(group_tables.values()))
    block_ids = assign_route_blocks(first["east"].values, first["north"].values, args.block_m)
    num_blocks = int(block_ids.max()) + 1
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, num_blocks, size=(args.n_boot, num_blocks))

    recalls, observed, rows = {}, {}, []
    for method, table in group_tables.items():
        if not np.array_equal(table["query"].values, first["query"].values):
            raise ValueError(f"{method} has a different list of queries from the other methods in the same group")
        matched = table["has_match"].values
        hits = (table[metric].values & matched)
        hit_sums = sum_per_block(hits, block_ids, num_blocks)
        query_counts = sum_per_block(matched, block_ids, num_blocks)
        recalls[method] = bootstrap_recalls(hit_sums, query_counts, draws)
        observed[method] = hit_sums.sum() / query_counts.sum()
        low, high = interval(recalls[method])
        rows.append({
            "method": method, "metric": metric, "n_queries": int(query_counts.sum()), "n_blocks": num_blocks,
            "mean": float(observed[method]), "ci_low": low, "ci_high": high,
        })

    difference_rows = []
    if args.reference_method in recalls:
        for method in recalls:
            if method == args.reference_method:
                continue
            gap = recalls[method] - recalls[args.reference_method]
            low, high = interval(gap)
            difference_rows.append({
                "method": method, "reference": args.reference_method, "metric": metric,
                "difference": float(observed[method] - observed[args.reference_method]),
                "ci_low": low, "ci_high": high, "excludes_zero": bool(low > 0 or high < 0),
            })
    return rows, difference_rows


def check_against_results(hits_path, intervals):
    """
    This function checks the script against the recall numbers of the run
    that produced the hits file. If a results.csv sits next to the hits
    file, it compares its Recall at 1 of every method, positive distance
    and direction with the mean computed here, and prints any pair that
    differs by more than a rounding error. When nothing is printed as
    different, the script counts the queries in the same way as the run.
    """
    results_path = os.path.join(os.path.dirname(hits_path), "results.csv")
    if not os.path.exists(results_path):
        print(f"no results.csv next to {hits_path}, so no check against it")
        return
    results = pd.read_csv(results_path)
    merged = intervals[intervals["metric"] == "hit@1"].merge(
        results, left_on=["method", "positive_m", "direction"], right_on=["checkpoint", "positive_m", "direction"]
    )
    wrong = merged[(merged["mean"] - merged["recall@1"]).abs() > 1e-9]
    print(f"check against {results_path}: {len(merged)} rows compared, {len(wrong)} different")
    for _, row in wrong.iterrows():
        print(f"  DIFFERENT {row['method']} {row['positive_m']} m {row['direction']}: "
              f"ours {row['mean']:.6f}, results.csv {row['recall@1']:.6f}")


def combine_hits(paths):
    """
    This function reads the hits files that belong to one run and stacks
    their rows into one table, so that methods from different files are
    scored together. It stops with an error if two files use the same
    method name, because the two methods could not be told apart.
    """
    tables = [load_hits(path) for path in paths]
    seen = {}
    for path, table in zip(paths, tables):
        for method in table["method"].unique():
            if method in seen:
                raise ValueError(f"method {method} is in both {seen[method]} and {path}")
            seen[method] = path
    return pd.concat(tables, ignore_index=True)


def parse_command_line_arguments():
    """
    This function reads the settings from the command line: the hits files,
    the route block length, the number of resamples, the random seed, the
    metrics, the reference method for the paired differences, and the
    output folder.
    """
    parser = argparse.ArgumentParser(description="Block bootstrap confidence intervals for recall.")
    parser.add_argument("--hits", nargs="+", action="append", required=True,
                        help="One run: the per_query_hits.csv files to score together. Repeat --hits for more runs.")
    parser.add_argument("--block-m", type=float, default=50.0, help="Length of one route block (m).")
    parser.add_argument("--n-boot", type=int, default=1000, help="Number of resamples.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics", nargs="+", default=["hit@1"], choices=["hit@1", "hit@5"])
    parser.add_argument("--reference-method", default="scan_context",
                        help="Method the paired differences are taken against.")
    parser.add_argument("--out", default="runs/bootstrap_ci")
    return parser.parse_args()


def main():
    """
    This function runs the whole script. For every hits file, every drive
    direction, every positive distance and every metric it runs the block
    bootstrap, prints the intervals, checks the means against results.csv,
    and writes ci.csv, ci_differences.csv and config.json to the output
    folder.
    """
    args = parse_command_line_arguments()
    os.makedirs(args.out, exist_ok=True)

    interval_rows, difference_rows = [], []
    for paths in args.hits:
        run = "+".join(os.path.basename(os.path.dirname(os.path.abspath(path))) for path in paths)
        table = combine_hits(paths)
        file_rows = []
        for (positive_m, direction), group in table.groupby(["positive_m", "direction"], sort=False):
            group_tables = {method: rows.reset_index(drop=True) for method, rows in group.groupby("method", sort=False)}
            for metric in args.metrics:
                rows, gaps = run_group(group_tables, metric, args)
                for row in rows + gaps:
                    row.update({"run": run, "positive_m": positive_m, "direction": direction})
                file_rows += rows
                difference_rows += gaps
        interval_rows += file_rows
        for path in paths:
            check_against_results(path, pd.DataFrame(file_rows))

    intervals = pd.DataFrame(interval_rows)
    differences = pd.DataFrame(difference_rows)
    first = ["run", "method", "positive_m", "direction", "metric"]
    intervals = intervals[first + [c for c in intervals.columns if c not in first]]
    intervals.to_csv(os.path.join(args.out, "ci.csv"), index=False)
    if len(differences):
        differences = differences[["run", "method", "reference", "positive_m", "direction", "metric"] +
                                  ["difference", "ci_low", "ci_high", "excludes_zero"]]
        differences.to_csv(os.path.join(args.out, "ci_differences.csv"), index=False)
    with open(os.path.join(args.out, "config.json"), "w") as file:
        json.dump(vars(args), file, indent=2)

    pd.set_option("display.width", 200)
    print("\nRecall with 95 percent block bootstrap intervals")
    print(intervals.round(3).to_string(index=False))
    if len(differences):
        print("\nPaired difference against the reference method")
        print(differences.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
