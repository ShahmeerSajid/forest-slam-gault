# Roadmap and state of the art notes (21 Nov 2026)

Status: working notes. The SOTA part comes from web search excerpts, not from reading the full papers. Check every
number in the paper before citing it.

## Where the project stands

The pipeline runs end to end. The current result (small gain from Oxford fine-tuning, loss from fine-tuning on one
Warthog day) is not yet a publishable contribution. See `README-Warthog_and_finetuning.md` for results.

## Candidate claims

1. **Adapt to a new robot without labels** (leading option). Any drive with odometry or GNSS becomes training data.
   Needs real cross-day positives and more sessions; show how many minutes of robot data close the gap.
2. **Cross-robot forest benchmark** (supporting). Release the Warthog drives with GNSS ground truth, protocol and
   baselines. Needs several sessions and public data.
3. **Forest-specific method** (risky). Trunk-based re-ranking of top-k candidates. TreeLoc and HOTFLoc++ already do
   close variants, so novelty must come from the combination. Motivation from our data: the right place is in the
   top 5 for about 85% of queries but first for only 57 to 61%.

## Field (unverified)

| Method | Idea | Code / weights |
|---|---|---|
| Scan Context | handcrafted polar descriptor | public |
| LoGG3D-Net | sparse conv, 2022, urban | public (our baseline) |
| MinkLoc3Dv2 | sparse conv | public |
| ForestLPR (CVPR 2025) | multiple BEV density images + Transformer | code: github.com/shenyanqing1105/ForestLPR-CVPR2025; Wild-Places weights on a file-share link (123865.com), not fetched. No single-scan API, BEV channel layout unverified, no rotation mechanism found in code. |
| HOTFLoc++ (Nov 2025, arXiv 2511.09170) | octree Transformer, re-ranking, 6-DoF | not checked |
| TreeLoc (2026, arXiv 2602.01501) | tree trunk histograms + triangle matching, non-learned | not checked |

Standard benchmark: Wild-Places (arXiv 2211.12732), handheld LiDAR. Reviewers will expect numbers on it, with the
Warthog drives as a second test.

## Experiments still needed

- Scan Context and ICP under the cross-session protocol; ForestLPR and one more recent method.
- Confidence intervals by route block; several seeds.
- More Warthog sessions, including a reverse-direction drive.
- Fine-tune with cross-day pairs; leave-one-day-out; data-size curve.
- Pose-graph test: do detected loops reduce trajectory error against GNSS?
- Failure analysis of the roughly 40% wrong first matches.
