| checkpoint                 |   correct-port % |   wrong-port % |   mean score | mean score CI   |   median lateral mm | median lateral mm CI   |   n |
|:---------------------------|-----------------:|---------------:|-------------:|:----------------|--------------------:|:-----------------------|----:|
| X-VLA BC (v4)              |              2.8 |            2.8 |         29.9 | [26.1, 33.8]    |                47.5 | [42.2, 54.2]           |  36 |
| Recap v1                   |              2.8 |            2.8 |         30.9 | [28.2, 33.8]    |                49.2 | [46.9, 52.8]           |  36 |
| Recap v1 retrained, seed 1 |              0   |            2.8 |         28.5 | [24.6, 32.5]    |                48.2 | [45.0, 51.6]           |  36 |
| Recap v1 retrained, seed 2 |              0   |            2.8 |         28.3 | [24.8, 31.4]    |                40.3 | [37.5, 46.2]           |  36 |
| Recap v1 retrained, seed 3 |              0   |            0   |         28.1 | [25.2, 30.9]    |                48.8 | [44.5, 52.2]           |  36 |
| Residual SAC (Nov 12)      |              0   |            2.8 |         23.9 | [21.5, 26.4]    |                42.4 | [36.3, 45.2]           |  36 |
| X-VLA + port estimate      |              2.8 |            0   |         31.8 | [29.2, 34.7]    |                47   | [38.3, 53.2]           |  36 |

95% CIs: bootstrap over runs within each board (10,000 reps). n = episodes (12 boards x repeats).
