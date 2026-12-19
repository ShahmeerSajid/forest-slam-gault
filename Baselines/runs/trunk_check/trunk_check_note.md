# Trunk extraction check (Task 3)

**What I did.** I took 10 evenly spaced scans from each of Wytham (Oxford), Warthog Oct 21 and Warthog Nov 4. In each scan I found the ground with CSF, kept the points 1.0 to 1.5 m above the fitted ground, and grouped nearby points with DBSCAN (0.5 m radius, at least 5 points). Each group is a trunk candidate. Two fixes were needed. A few stray points far below the ground fooled CSF in some Wytham scans, so I drop points more than 1 m below the 5th percentile height before the ground fit. Side views also showed that many candidates are low bushes, so I mark a candidate as tall (a likely trunk) when the points above it form an unbroken column, with no gap over 1 m, up to 3 m above the ground. Code: `trunk_check.py` and `side_view_check.py`. Pictures and tables: `runs/trunk_check/<site>/`.

**Trunk candidates per scan, with the tall ones in brackets** (scan 1 to 10 along the route)

| Site | Candidates (tall) | Mean candidates | Mean tall |
|---|---|---|---|
| Wytham | 49 (39), 36 (30), 25 (16), 45 (39), 48 (33), 36 (21), 24 (9), 20 (14), 55 (31), 47 (31) | 38.5 | 26.3 |
| Warthog Oct 21 | 34 (15), 5 (1), 20 (0), 19 (7), 34 (17), 47 (16), 25 (8), 56 (20), 42 (18), 15 (8) | 29.7 | 11.0 |
| Warthog Nov 4 | 8 (0), 41 (28), 35 (14), 35 (16), 25 (14), 39 (25), 30 (3), 18 (3), 14 (7), 9 (0) | 25.4 | 11.0 |

**Checks.** Side views of four Warthog scans show that the fitted ground and the 1.0 to 1.5 m band are in the right place. The band sits about 1 m above the ground, and the nearest ground point is 0.2 to 0.7 m away on average.

**Where it failed.**
- **Low plants.** Only about 40% of the Warthog candidates are tall (110 of 297 and 110 of 254), against 68% at Wytham (263 of 385). In Oct 21 scan 3 and Nov 4 scan 6 the candidates sit on straight lines, and the side views show flat layers of low points with no tall columns. Oct 21 scan 3 has 20 candidates and none is tall. A few tall candidates still sit on such lines (Oct 21 scan 10), and Nov 4 scan 6 has a straight row of about 20 tall candidates that could be a tree line or a fence. I have not checked that row from the side.
- **Slopes.** In Wytham scans 3, 6, 7 and 8 the band shows dense arcs that I think are sloping ground. I have not checked this from the side. Fewer candidates are tall there (for example 9 of 24 in scan 7).
- **Few points.** Oct 21 scan 2 and Nov 4 scans 1 and 10 have little in the band and give 5 to 9 candidates.
- **Distance.** Trunks far from the sensor are sparsely sampled and can be missed, so the tall test is on the cautious side.

**Is it good enough to match scans with?** Not yet. Even the tall candidates jump from 0 to 28 between scans of the same drive. I judged what is a trunk by eye, because we have no map of the real trees. The test that matters is whether the tall candidates at the same place show up again in the Oct 21 and Nov 4 drives. I have not run that.
