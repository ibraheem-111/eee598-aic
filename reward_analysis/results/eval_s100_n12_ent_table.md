| checkpoint                                   |   correct-port % |   wrong-port % |   mean score | mean score CI   |   median lateral mm | median lateral mm CI   |   n |
|:---------------------------------------------|-----------------:|---------------:|-------------:|:----------------|--------------------:|:-----------------------|----:|
| X-VLA BC (v4)                                |              0   |            0   |         29.5 | [26.9, 32.0]    |                51.8 | [42.7, 57.3]           |  36 |
| DSRL ±1.5 rec. reward, seed 0                |             11.1 |            2.8 |         33   | [29.5, 36.5]    |                39.5 | [38.6, 53.1]           |  36 |
| DSRL ±1.5 rec. reward, seed 1                |              0   |            2.8 |         28.3 | [24.6, 31.8]    |                38.2 | [26.8, 42.9]           |  36 |
| DSRL ±1.5 rec. reward, seed 2                |              2.8 |            0   |         30.6 | [27.7, 33.9]    |                38.7 | [37.2, 41.8]           |  36 |
| DSRL ±1.5 rec. reward, seed 3                |              8.3 |            2.8 |         34.3 | [30.5, 38.1]    |                45.7 | [42.8, 48.7]           |  36 |
| DSRL ±1.5 rec. reward, seed 4                |              0   |            0   |         25.7 | [22.4, 28.7]    |                54.8 | [52.9, 65.5]           |  36 |
| DSRL ±1.5 rec. reward, seed 5                |              0   |            0   |         26.4 | [23.8, 28.9]    |                43.6 | [41.4, 45.3]           |  36 |
| DSRL ±1.5 rec. reward, paper entropy, seed 0 |             11.1 |            5.6 |         33   | [28.3, 37.9]    |                36.5 | [30.5, 39.8]           |  36 |
| DSRL ±1.5 rec. reward, paper entropy, seed 1 |              0   |            0   |         24   | [21.7, 26.3]    |                77   | [62.6, 95.1]           |  36 |
| DSRL ±1.5 rec. reward, paper entropy, seed 2 |              0   |            2.8 |         25.3 | [21.6, 28.6]    |                63.3 | [56.5, 67.4]           |  36 |

95% CIs: bootstrap over runs within each board (10,000 reps). n = episodes (12 boards x repeats).
