| policy | n | failed | median lateral mm [95% CI] | median depth above entrance mm [95% CI] | lateral > depth |
|---|---|---|---|---|---|
| Base X-VLA v4 (4 batches) | 144 | 141 | 44.0 [41.0, 48.4] | -2.2 [-2.2, -2.1] | 134/141 |
| Recap v1 retrained, 3 seeds | 108 | 108 | 45.9 [42.4, 50.2] | -2.2 [-2.3, -2.2] | 102/108 |
| DSRL ±1.5, original reward, 6 seeds | 216 | 216 | 61.6 [56.4, 66.1] | -2.3 [-17.9, -2.2] | 198/216 |
| DSRL ±1.5, recommended reward, 6 seeds | 216 | 208 | 46.8 [42.6, 49.5] | -2.3 [-16.6, -2.2] | 191/208 |
| DSRL ±1.5, rec. reward, paper entropy, 3 seeds | 108 | 104 | 56.9 [44.0, 65.8] | -2.2 [-9.5, -2.1] | 95/104 |

Failure classes (face threshold 10 mm; counts of failed episodes):

| policy | failed | wrong port | contact / force | drift stop | at face, lateral miss | at face, aligned | never reached face |
|---|---|---|---|---|---|---|---|
| Base X-VLA v4 (4 batches) | 141 | 1 | 26 | 12 | 92 | 6 | 4 |
| Recap v1 retrained, 3 seeds | 108 | 2 | 17 | 11 | 76 | 2 | 0 |
| DSRL ±1.5, original reward, 6 seeds | 216 | 6 | 32 | 21 | 120 | 0 | 37 |
| DSRL ±1.5, recommended reward, 6 seeds | 208 | 1 | 36 | 23 | 137 | 0 | 11 |
| DSRL ±1.5, rec. reward, paper entropy, 3 seeds | 104 | 3 | 14 | 9 | 72 | 1 | 5 |

Sensitivity (face threshold 5 / 10 / 20 mm): never reached face, at face lateral miss

- Base X-VLA v4 (4 batches): 4 / 92 @ 5 mm, 4 / 92 @ 10 mm, 4 / 92 @ 20 mm
- Recap v1 retrained, 3 seeds: 0 / 76 @ 5 mm, 0 / 76 @ 10 mm, 0 / 76 @ 20 mm
- DSRL ±1.5, original reward, 6 seeds: 39 / 118 @ 5 mm, 37 / 120 @ 10 mm, 26 / 131 @ 20 mm
- DSRL ±1.5, recommended reward, 6 seeds: 11 / 137 @ 5 mm, 11 / 137 @ 10 mm, 9 / 139 @ 20 mm
- DSRL ±1.5, rec. reward, paper entropy, 3 seeds: 6 / 71 @ 5 mm, 5 / 72 @ 10 mm, 2 / 75 @ 20 mm
