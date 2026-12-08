| variant | seeds | blow-ups | median α (last 20) | median \|Q\| | median fixed point | median sat. | median entropy | median return |
|---|---|---|---|---|---|---|---|---|
| a  his setting (H̄ −600, α·log π in y) | 10.0 | 10/10.0 | 4.86e+03 | 6.91e+10 | -1.43e+09 | 100.0% | -6838 | 27.4 |
| b  paper setting (H̄ −300, no α·log π in y) | 10.0 | 10/10.0 | 7.54 | 1.36e+10 | 17.2 | 100.0% | -6838 | 27.2 |
| c  a, no α·log π in y | 10.0 | 10/10.0 | 6.24 | 1.24e+10 | 17.3 | 100.0% | -6838 | 27.1 |
| d  a, H̄ −300 | 10.0 | 10/10.0 | 5.47e+03 | 7.45e+10 | -1.63e+09 | 100.0% | -6838 | 27.1 |
| e  a, fixed α 0.1 | 10.0 | 10/10.0 | 0.1 | 5.1e+10 | -2.21e+04 | 100.0% | -6843 | 27.0 |
| f1 a, time-out = terminal | 10.0 | 10/10.0 | 5.04e+03 | 3.38e+10 | -1.47e+09 | 100.0% | -6838 | 27.1 |
| f2 a, τ halved | 10.0 | 10/10.0 | 2.14e+03 | 2.07e+10 | -6.41e+08 | 100.0% | -6836 | 27.2 |

Pre-registered verdicts:

- (0) a blows up in 10/10 → toy reproduces the blow-up
- c: no blow-up in 0/10 → not shown (α·log π in the critic target is necessary for the blow-up)
- d: no blow-up in 0/10 → not shown (the −600 target is necessary)
- e: no blow-up in 0/10 → not shown (α auto-tuning is necessary)
- b: no blow-up in 0/10 → not shown (the paper setting prevents it)
- f1: no blow-up in 0/10 → not shown (time-out bootstrapping is necessary)
- f2: no blow-up in 0/10 → not shown (target-network speed is necessary)
- none of c, d, e qualifies → "no single cause among these"
