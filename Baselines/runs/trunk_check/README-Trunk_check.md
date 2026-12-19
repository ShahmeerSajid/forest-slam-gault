# Trunk check: can we find tree trunks in a scan?

## Why we did this

Matching scans of a forest is hard because the forest looks alike everywhere. Tree trunks might help. They stay in the same place from one visit to the next, and they do not depend much on which LiDAR took the scan. Before building anything on that idea, William asked for a quick test: can a simple method find trunks in our scans, and is it good enough to match scans with?

The two LiDARs (Oxford and Warthog) sit at different heights. So we measure height from the ground we fit in each scan, not from the sensor. That way we cut the forest at the same height in every scan.

## What we did

1. We took 10 scans, spread evenly along the route, from each of three places: Wytham (Oxford), Warthog Oct 21 and Warthog Nov 4.
2. In each scan we found the ground (with a tool called CSF) and worked out how high every point is above the ground under it.
3. We kept only the points between 1.0 m and 1.5 m above the ground. At this height we mostly see trunks, because it is under the branches and above the small plants.
4. We grouped the points that are close together (within 0.5 m). Each group is a trunk candidate.
5. We saved a top-down picture of every scan with the candidates circled.

Two things went wrong at first, and we fixed them:
- A few scans had stray points far below the real ground, and the ground finder got fooled by them. We now drop those points first.
- Many candidates were low bushes, not trunks. A trunk is a tall column and a bush is not. So we also check if the points above a candidate go up to at least 3 m without a big gap. Those are called "tall" (red circles). The others are "short" (orange circles).

We also drew side views of some scans, to check that the ground and the 1.0 to 1.5 m slice are in the right place. They are.

## Results

| Place | Candidates per scan (average) | Tall per scan (average) | Share that are tall |
|---|---|---|---|
| Wytham | 38.5 | 26.3 | 68% |
| Warthog Oct 21 | 29.7 | 11.0 | 37% |
| Warthog Nov 4 | 25.4 | 11.0 | 43% |

- **Wytham works fairly well.** Most candidates are tall, and the pictures look like a real forest. It does worse on slopes, where the 1.0 to 1.5 m slice cuts through the ground.
- **Warthog is harder.** Less than half of the candidates are tall. Many candidates sit on perfectly straight lines. The side views show that these lines are flat layers of low plants, with no tall columns. Oct 21 scan 3 has 20 candidates and none is tall.
- **Some scans have almost nothing to find**, for example Oct 21 scan 2 and Nov 4 scans 1 and 10, because there are few points in the 1.0 to 1.5 m band.
- **The numbers jump around.** Even the tall candidates go from 0 to 28 between scans of the same drive.

## What we can conclude

- The method finds trunks in dense forest, but it also finds a lot of low plants, so it is **not good enough yet to match scans with**.
- The ground finding and the height measuring are correct. The weak point is the low plants, not the code.
- We only judged the results by eye. We have no map of the real trees, so we cannot say how many candidates are real trunks.
- The test that matters next is whether the tall candidates at the same place show up again in the Oct 21 and Nov 4 drives. We have not run it.

## Files

- `trunk_check.py` runs the check. `side_view_check.py` draws the side views. `ground_diagnosis.py` was used to find the stray low points problem.
- `runs/trunk_check/<place>/` has the pictures and `summary.csv` (one row per scan). `runs/trunk_check_side_view/` has the side views.
- `runs/trunk_check/trunk_check_note.md` is the short note sent to William.

To run it again:

```bash
python3 trunk_check.py --site-folder wytham_data_trunk_check --site-name wytham
python3 trunk_check.py --site-folder /Users/shahmeer/warthog_data/warthog_oct21_sub_data --site-name warthog_oct21
python3 trunk_check.py --site-folder /Users/shahmeer/warthog_data/warthog_nov04_sub_data --site-name warthog_nov04
```
