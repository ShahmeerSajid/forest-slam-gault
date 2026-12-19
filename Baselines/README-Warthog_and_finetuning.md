# LoGG3D-Net fine-tuning and Warthog cross-session test

What was done, how to reproduce it, and what is open. Written for people without a GPU: sections marked
**(GPU)** need the Docker image, everything else runs on a laptop CPU.

## 1. What was done

1. **Fine-tune on Oxford forests (GPU).** LoGG3D-Net (MulRan weights) fine-tuned on Stein-am-Rhein, Forest of Dean and
   Evo, Wytham held out. `finetune_logg3d.py`, `make_logg3d_training_pickle.py`. Run record: `runs/wytham_lr1e-4/`.
2. **Score on held-out Wytham.** Pretrained AUC 0.806; fine-tuned epoch 4 AUC 0.979, F1 0.897. Small test (240 pairs),
   random negatives inside one drive. Not comparable to published benchmarks.
3. **Warthog cross-session test.** Two drives of the same route (Oct 21 and Nov 4 2026) from the Warthog robot
   (Ouster 32x1024, mounted upside-down). Scans thinned to ~1.2 m spacing, ground truth from GNSS (not SLAM).
   `cross_session_eval.py`. Results: `runs/cross_session/results.csv`.
4. **Fine-tune on one Warthog day, test on the other (GPU).** Trained on the thinned Oct 21 drive (1112 scans, 10
   epochs, lr 1e-4, from the MulRan weights), scored against Nov 4. Run record `runs/warthog_oct21_lr1e-4/`; scores in
   `runs/cross_session_oct21ft/` (epochs 0-2) and `runs/cross_session_oct21ft_late/` (epochs 3-9).
   **Result: negative.** Recall@1 falls every epoch (0.549 at epoch 0, 0.383 at epoch 9, pretrained 0.568).
5. **Yaw sensitivity (GPU).** Query scans rotated 0/90/180 degrees, `--query-yaw`, results in `runs/cross_session_yaw/`.
   **Result: almost no effect** (see section 2).

## 2. Results so far (cross-session, positives within 5 m, mean of both directions)

| Checkpoint | Recall@1 | Recall@5 | Recall@1% | AUC | AP |
|---|---|---|---|---|---|
| pretrained (MulRan) | 0.568 | 0.852 | 0.927 | 0.968 | 0.354 |
| Oxford fine-tune, epoch 0 | 0.530 | 0.804 | 0.896 | 0.971 | 0.376 |
| Oxford fine-tune, epoch 4 | 0.611 | 0.856 | 0.936 | 0.977 | 0.444 |

| Checkpoint | Recall@1 | Recall@5 | AUC | AP |
|---|---|---|---|---|
| Oct 21 fine-tune, epoch 0 | 0.549 | 0.820 | 0.983 | 0.462 |
| Oct 21 fine-tune, epoch 3 | 0.480 | 0.760 | 0.980 | 0.452 |
| Oct 21 fine-tune, epoch 9 (last) | 0.383 | 0.610 | 0.958 | 0.337 |

Oct 21 fine-tune rows are not comparable like for like: every query pair contains an Oct 21 scan the model trained on,
so they are if anything optimistic. Epoch 9 is the last epoch, reported as the result; no epoch was picked on the test.

Yaw test (query scans rotated about z, database upright), Recall@1 at 5 m:

| Model | 0 deg | 90 deg | 180 deg |
|---|---|---|---|
| pretrained | 0.568 | 0.564 | 0.586 |
| Oxford fine-tune, epoch 4 | 0.611 | 0.571 | 0.630 |

Rotation barely matters, likely because LoGG3D-Net trains with random rotation. Note that the cross-session test is
already a reverse-direction test: the two days drove the route in opposite directions (see section 4).

Held-out Oxford Wytham (different protocol, 240 pairs, random negatives inside one drive): pretrained AUC 0.806,
Oxford fine-tune epoch 4 AUC 0.979, F1 0.897. See `runs/wytham_lr1e-4/scores/`.

Chance Recall@1 is 0.007. About 1000 correlated queries along one 1.4 km route, one seed. The result is not a
state-of-the-art claim.

Block-bootstrap intervals (Shahmeer's `bootstrap_ci.py` on branch `shameer-baselines`, 50 m blocks, 1000 resamples,
paired; per-query hits in `runs/cross_session_thinned/`), Recall@1 at 5 m, difference against pretrained,
Oct 21 -> Nov 4 / Nov 4 -> Oct 21:

| Checkpoint | Difference | 95% interval |
|---|---|---|
| Oxford fine-tune, epoch 4 | +0.041 / +0.046 | [-0.006, 0.088] / [-0.008, 0.100] |
| Oct 21 fine-tune, epoch 9 | -0.169 / -0.200 | [-0.248, -0.085] / [-0.273, -0.125] |

So the Oxford gain is not distinguishable from zero on this test; the Oct 21 drop is. Scan Context on the same queries
(branch `shameer-baselines`) gets Recall@1 0.958 / 0.964, 0.36 / 0.34 above the Oxford fine-tune, intervals
[0.31, 0.41] / [0.28, 0.39].

Scan Context Recall@1 is higher at 3 m (0.972 / 0.974) than at 5 m (0.958 / 0.964) because the two
settings do not score the same queries. Recall@1 only counts queries that have a true match inside the
positive distance. At 3 m the harder queries, whose closest true match is 3 to 5 m away, drop out
(983 to 895 in Oct 21 -> Nov 4, 960 to 869 in Nov 4 -> Oct 21), so the queries that remain are easier.

ICP at the looser 1.5 m threshold hurts at the 3 m setting. Scan Context + ICP (1.5 m) scores Recall@1 of 0.883 / 0.886 (Oct 21 -> Nov 4 / Nov 4 -> Oct 21), which is 0.089 / 0.087 below Scan Context (0.972 / 0.974). The block-bootstrap intervals of the paired difference, [-0.138, -0.052] and [-0.128, -0.049], exclude zero. The ICP setting used from now on is 0.75 m, and 1.5 m is kept only as a sensitivity check.

## 2b. What we tried, and what we learned

| Tried | Outcome |
|---|---|
| Fine-tune on 3 Oxford sites, hold out Wytham | Works on Wytham (AUC 0.81 to 0.98). Small gain on Warthog (Recall@1 0.57 to 0.61). |
| Constant 4th input channel, 1.0 vs 0.0 | Under 0.5 points difference. |
| Within-drive loop closure labels on Warthog (1.5 m) | 0 positives. The apparent mid-run revisit was a stationary pause; only end-to-start closes. |
| Cross-session labels from GNSS instead of SLAM | Works. KISS vs GNSS needs a reflection (mirrored frame from the upside-down mount). |
| Fine-tune on one Warthog day | Worse every epoch. Probable cause: only neighbouring scans (within 3 m, same pass) are available as positives, so the model learns that adjacent scans match. Not proven. |
| Yaw rotation of queries | No meaningful effect. |
| NCCL for single-GPU training in Docker | Hangs. Gloo backend works. |

Not tried yet: fine-tuning with real cross-day positives (needs a third day to test on), ForestLPR under this
protocol, multiple seeds, pose-graph test. Scan Context, Scan Context + ICP and block-bootstrap confidence intervals
are on branch `shameer-baselines` (`cross_session_handcrafted.py`, `bootstrap_ci.py`).

## 3. Reproduce

Environment: `docker build -t logg3d:cu128 Baselines/docker` then `Baselines/docker/run.sh <command>`
(`DATA_ROOT` selects the folder mounted at `/data`). LoGG3D-Net is cloned separately into `Baselines/LoGG3D-Net`
and patched with `patch_logg3d_for_oxford.py`; it is not tracked in this repo.

```
# Warthog bag -> site folder (CPU, ~11 min per bag). KISS-ICP poses + voxelised, upright clouds
python "Gault Data/process_warthog_lidar.py" --bag-folder <bag> --output-folder <site>
python "Gault Data/gnss_scan_positions.py" ...        # <site>/gnss_poses.csv, shared ENU origin
# thin to ~1.2 m spacing (hard-links the clouds)
python "Gault Data/subsample_and_label_site.py" --site-folder <site> --out-folder <site>_sub
# score checkpoints on the cross-session task (GPU)
docker/run.sh python3 cross_session_eval.py --data-root /data --out runs/<name> \
    --checkpoint pretrained=checkpoints/mulran_10cm/<file>.pth --query-yaw 0 90 180
# fine-tune on a thinned Warthog day (GPU)
python3 make_logg3d_training_pickle.py --project-root <dir> --train-sites <site>_sub --output-name x.pickle
docker/run.sh python3 finetune_logg3d.py --run-name x --pickle x.pickle --data-root /data --hold-out none --epochs 10 --reason "..."
```

## 4. Things that will bite you

- The Warthog LiDAR is mounted upside-down: saved clouds are rotated 180 deg about x; the KISS-ICP frame is mirrored
  relative to ENU. Comparing KISS to GNSS needs a fit that allows a reflection (RMSE 0.8 m with, 187 m without).
- Neither Warthog bag has loop closures inside a single drive. Labels must be cross-session (GNSS), and training
  positives from one day are only neighbouring scans (within 3 m).
- Docker: NCCL hangs on a single GPU, so torchpack uses `gloo` (`TORCHPACK_BACKEND`); `RDMAV_FORK_SAFE=1` is needed.
- Training pickles store relative paths; data must be mounted under the same site folder names.
- Large data (bags, scans, checkpoints) is not in git.
- The two Warthog drives went round the route in opposite directions: for 945 of the 983 Oct 21 scans with a Nov 4
  match within 5 m, the GNSS headings differ by more than 150 deg, and Scan Context's best rotation agrees. Every
  cross-session match therefore sees the place from the other side.
- The thinned folders (`warthog_*_sub_data`, the tar sent to Shahmeer) were thinned before the GNSS validity filter, so
  their row 0 has `valid = 0` and the first valid scan of each drive is missing. `cross_session_eval.py` on them gives
  1111 / 1051 queries instead of 1112 / 1052; the missing scans have no cross-day match. To compare per query with
  the handcrafted baselines, score LoGG3D-Net on the thinned folders (`runs/cross_session_thinned/`).

## 5. Open work

- Baselines under the same protocol: Scan Context and ICP are done (branch `shameer-baselines`); next ForestLPR,
  HOTFLoc++ and TreeLoc where code and weights are public.
- Confidence intervals for the LoGG3D-Net rows (per-query hits in `runs/cross_session_thinned/`); multiple seeds;
  more Warthog sessions and a revisit-heavy drive.
- Yaw robustness; trunk-based re-ranking (check novelty against TreeLoc and HOTFLoc++ first).
- Downstream check: add detected loop closures to a pose graph and compare trajectory error with GNSS.
