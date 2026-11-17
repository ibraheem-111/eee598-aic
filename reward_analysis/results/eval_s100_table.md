| checkpoint    |   correct-port % |   wrong-port % |   mean score | mean score CI   |   median lateral mm | median lateral mm CI   |   n |
|:--------------|-----------------:|---------------:|-------------:|:----------------|--------------------:|:-----------------------|----:|
| X-VLA BC (v4) |              0   |            2.8 |         26.9 | [22.7, 30.6]    |                32.1 | [26.7, 41.3]           |  36 |
| Recap v1      |              0   |            5.6 |         26.2 | [23.6, 29.1]    |                46   | [41.5, 52.9]           |  36 |
| Recap v2      |              2.8 |            2.8 |         28.6 | [25.3, 32.1]    |                46.1 | [42.6, 50.1]           |  36 |

95% CIs: bootstrap over runs within each board (10,000 reps). n = episodes (12 boards x repeats).
