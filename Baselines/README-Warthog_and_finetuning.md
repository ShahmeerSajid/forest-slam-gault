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
4. **Fine-tune on one Warthog day, test on the other (GPU).** Run record `runs/warthog_oct21_lr1e-4/`; scores in
   `runs/cross_session_oct21ft/` (may still be filling in).
5. **Yaw sensitivity (GPU).** Query scans rotated 0/90/180 degrees, `--query-yaw`, results in `runs/cross_session_yaw/`.

## 2. Results so far (cross-session, positives within 5 m, mean of both directions)

| Checkpoint | Recall@1 | Recall@5 | Recall@1% | AUC | AP |
|---|---|---|---|---|---|
| pretrained (MulRan) | 0.568 | 0.852 | 0.927 | 0.968 | 0.354 |
| Oxford fine-tune, epoch 0 | 0.530 | 0.804 | 0.896 | 0.971 | 0.376 |
| Oxford fine-tune, epoch 4 | 0.611 | 0.856 | 0.936 | 0.977 | 0.444 |

Chance Recall@1 is 0.007. About 1000 correlated queries along one 1.4 km route, one seed: differences of a few points
are suggestive only. No confidence intervals yet. The result is not a state-of-the-art claim; no other methods have been
run under this protocol yet (see Open work).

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

## 5. Open work

- Baselines under the same protocol: Scan Context and ICP (`scan_context_baseline.py`, `icp_baseline.py`), then
  ForestLPR, HOTFLoc++ and TreeLoc where code and weights are public.
- Bootstrap confidence intervals by route segment; multiple seeds; more Warthog sessions and a revisit-heavy drive.
- Yaw robustness; trunk-based re-ranking (check novelty against TreeLoc and HOTFLoc++ first).
- Downstream check: add detected loop closures to a pose graph and compare trajectory error with GNSS.
