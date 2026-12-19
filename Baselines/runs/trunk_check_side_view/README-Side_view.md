# Side view check: is the ground fit right?

## Why we did this

In the trunk check (`README-Trunk_check.md`) we keep the points between 1.0 m and 1.5 m above the ground. That only makes sense if the ground was found in the right place. The top-down pictures cannot show this, because they only show the points that are already in the 1.0 to 1.5 m slice. So we drew each scan from the side, to see the ground, the slice and the trees together.

## What we did

`side_view_check.py` takes a thin slice of a scan (a few metres wide in y) and draws it with x along the bottom and height z up the side.
- **Blue** points are what the ground finder (CSF) called ground.
- **Red** points are the ones in the 1.0 to 1.5 m slice.
- **Grey** points are everything else.

If the blue points follow the real ground and the red points sit about 1 m above them, the ground fit is right. A tree trunk shows up as a tall column of grey points.

The script also saves `side_view_stats.csv`. For every point in the slice, it says how far away the nearest ground point is. This matters because the height of a point is taken from the ground points near it. If they are far away, the height cannot be trusted.

We can also move the slice (`--slice-centre-y-m`), to look at a feature at another place in the scan, such as one of the straight lines.

## Results

We looked at four Warthog scans from the side: Oct 21 scans 3 and 6, and Nov 4 scans 2 and 6.

| Scan | Median distance, slice point to nearest ground (m) | Share of slice points with ground farther than 3 m |
|---|---|---|
| Oct 21 scan 3 | 0.19 | 10% |
| Oct 21 scan 6 | 0.29 | 4% |
| Nov 4 scan 2 | 0.65 | 9% |
| Nov 4 scan 6 | 0.30 | 2% |

- **The ground and the slice are in the right place.** In every picture the red points sit about 1 m above the blue ground, and the ground is close to the points that use it. So the height measuring in `trunk_check.py` is correct.
- **The straight lines are low plants, not trunks.** We moved the slice onto the straight line in Oct 21 scan 3 (y = -8 m) and on the line in Nov 4 scan 6 (y = 15 m). Both are flat layers of low points, from the ground up to about 1 to 3 m, with no tall columns. The 1.0 to 1.5 m slice cuts through these layers, so the candidates there are not trunks.
- **Real trunks look different.** They are tall columns of grey points, for example in Oct 21 scan 6 (x around -18 m) and Nov 4 scan 2 (x around 31 m, about 13 m tall). In Nov 4 scan 2 the tree has almost no red points on it, because the scan is sparse that far from the sensor.

## What we can conclude

- The problem is not the ground fit. The problem is that the 1.0 to 1.5 m slice also catches low plants.
- This is why we added the "tall" test to `trunk_check.py`. A candidate only counts as tall if there is an unbroken column of points above it, up to 3 m.

## How to run it

```bash
python3 side_view_check.py --site-folder /Users/shahmeer/warthog_data/warthog_oct21_sub_data --site-name warthog_oct21 --scan-numbers 3 6
python3 side_view_check.py --site-folder /Users/shahmeer/warthog_data/warthog_oct21_sub_data --site-name warthog_oct21 --scan-numbers 3 --slice-centre-y-m -8 --slice-half-width-m 2
```

Pictures and `side_view_stats.csv` are saved in `runs/trunk_check_side_view/<site name>/`. Scan numbers count from 1 along the route, the same as in `trunk_check.py`.
