| method       | batch               | policy                                         | base                    |   n |   mean |   base_mean |   correct |   wrong |   median_lateral_mm | diff [paired CI]    | two-way CI    | unpaired CI    | drop one board   |   boards_ahead |   seeds_above_base | seed_means                    |
|:-------------|:--------------------|:-----------------------------------------------|:------------------------|----:|-------:|------------:|----------:|--------:|--------------------:|:--------------------|:--------------|:---------------|:-----------------|---------------:|-------------------:|:------------------------------|
| Recap        | eval_s100           | Recap v1 (his checkpoint)                      | v4                      |  36 |   26.2 |        26.9 |         0 |       2 |                46   | -0.7 [-5.2, 3.5]    |               | [-5.3, 3.8]    | -1.5 to +0.7     |              5 |                nan |                               |
| Recap        | eval_s100           | Recap v2 (his checkpoint)                      | v4                      |  36 |   28.6 |        26.9 |         1 |       1 |                46.1 | +1.8 [-3.7, 6.9]    |               | [-3.5, 7.0]    | +0.4 to +3.7     |              8 |                nan |                               |
| Recap        | eval_s100           | Recap, original labels (control)               | v4                      |  36 |   27.2 |        26.9 |         0 |       0 |                52.5 | +0.3 [-5.4, 5.7]    |               | [-4.2, 5.0]    | -1.2 to +2.0     |              6 |                nan |                               |
| Recap        | eval_s100           | Recap, fixed labels                            | v4                      |  36 |   24.5 |        26.9 |         0 |       0 |                45.9 | -2.4 [-8.4, 3.0]    |               | [-8.0, 3.4]    | -3.6 to -0.3     |              6 |                nan |                               |
| Recap        | eval_s100           | Recap, fixed labels, round 2                   | v4                      |  36 |   26.5 |        26.9 |         0 |       0 |                53.6 | -0.3 [-5.3, 4.7]    |               | [-4.8, 4.2]    | -1.9 to +1.0     |              7 |                nan |                               |
| Recap        | eval_s100           | Recap, fixed labels − control                  | control                 |  36 |   24.5 |        27.2 |         0 |       0 |                45.9 | -2.7 [-8.7, 3.4]    |               | [-7.6, 2.0]    | -4.7 to -0.9     |              7 |                nan |                               |
| Reproduction | eval_s100_n12_repro | Recap v1 (his checkpoint)                      | v4                      |  36 |   30.9 |        29.9 |         1 |       1 |                49.2 | +1.0 [-6.3, 8.4]    |               | [-3.7, 5.9]    | -1.2 to +3.0     |              5 |                nan |                               |
| Reproduction | eval_s100_n12_repro | Recap v1 retrained, 3 seeds                    | v4                      | 108 |   28.3 |        29.9 |         0 |       2 |                45.9 | -1.6 [-5.6, 2.2]    | [-6.2, 2.6]   | [-6.0, 2.7]    | -2.7 to -0.5     |              5 |                  0 | 28.5 28.3 28.1                |
| Reproduction | eval_s100_n12_repro | Recap v1 retrained − his checkpoint            | his Recap v1            | 108 |   28.3 |        30.9 |         0 |       2 |                45.9 | -2.6 [-7.9, 1.8]    | [-8.1, 2.3]   | [-6.2, 0.6]    | -3.7 to -0.7     |              5 |                  0 | 28.5 28.3 28.1                |
| Reproduction | eval_s100_n12_repro | Residual SAC (Nov 12)                          | v4                      |  36 |   23.9 |        29.9 |         0 |       1 |                42.4 | -6.0 [-14.7, 1.7]   |               | [-10.3, -1.3]  | -7.7 to -3.1     |              5 |                nan |                               |
| Reproduction | eval_s100_n12_repro | X-VLA + port estimate                          | v4                      |  36 |   31.8 |        29.9 |         1 |       0 |                47   | +1.8 [-3.3, 6.6]    |               | [-2.8, 6.7]    | +0.6 to +3.7     |              7 |                nan |                               |
| DSRL         | eval_s100           | DSRL ±5, 3 seeds                               | v4                      | 108 |   12.8 |        26.9 |         0 |       0 |               115.9 | -14.0 [-19.6, -8.8] | [-21.2, -6.7] | [-18.1, -10.0] | -15.2 to -12.6   |              0 |                  0 | 8.4 13.2 16.9                 |
| DSRL         | eval_s100           | DSRL ±1.5, Nov 15 agent (1st eval)             | v4                      |  36 |   35.4 |        26.9 |         2 |       1 |                37.9 | +8.5 [1.6, 17.7]    |               | [3.5, 14.0]    | +4.8 to +9.6     |              8 |                nan |                               |
| DSRL         | eval_s100_n12_b15   | DSRL ±1.5, Nov 15 agent (re-run)               | v4                      |  36 |   31.3 |        29.4 |         0 |       0 |                40   | +1.9 [-4.3, 8.0]    |               | [-3.2, 6.4]    | +0.2 to +3.9     |              6 |                nan |                               |
| DSRL         | eval_s100_n12_b15   | DSRL ±1.5, his reward, 6 seeds                 | v4                      | 216 |   22.8 |        29.4 |         0 |       6 |                61.6 | -6.6 [-12.5, -0.6]  | [-13.8, 0.2]  | [-10.4, -3.1]  | -8.3 to -4.8     |              3 |                  0 | 25.2 24.3 15.2 23.8 23.6 24.9 |
| DSRL         | eval_s100_n12_rec   | DSRL ±1.5, his reward, 6 seeds (re-run)        | v4                      | 216 |   23.1 |        30.9 |         0 |       7 |                62.8 | -7.8 [-12.8, -2.8]  | [-14.5, -1.7] | [-12.0, -3.5]  | -9.1 to -6.2     |              3 |                  0 | 26.5 23.8 18.3 20.2 24.1 25.9 |
| DSRL         | eval_s100_n12_rec   | DSRL ±1.5, recommended reward, 6 seeds         | v4                      | 216 |   28.7 |        30.9 |         8 |       1 |                45.7 | -2.2 [-6.2, 1.6]    | [-6.9, 2.9]   | [-6.7, 2.5]    | -3.1 to -1.2     |              5 |                  1 | 29.0 28.8 32.3 29.6 24.8 27.6 |
| DSRL         | eval_s100_n12_rec   | Recommended − his reward                       | his-reward seeds        | 216 |   28.7 |        23.1 |         8 |       1 |                45.7 | +5.5 [1.6, 9.9]     | [-0.0, 12.3]  | [3.8, 7.2]     | +4.4 to +6.4     |              8 |                  6 | 29.0 28.8 32.3 29.6 24.8 27.6 |
| DSRL         | eval_s100_n12_ent   | DSRL ±1.5, rec. reward, paper entropy, 3 seeds | v4                      | 108 |   27.4 |        29.5 |         4 |       3 |                53.2 | -2.1 [-7.9, 4.4]    | [-9.5, 7.6]   | [-5.5, 1.3]    | -4.4 to -0.6     |              4 |                  1 | 33.0 24.0 25.3                |
| DSRL         | eval_s100_n12_ent   | DSRL ±1.5, rec. reward, his entropy (re-run)   | v4                      | 216 |   29.7 |        29.5 |         8 |       3 |                44.3 | +0.2 [-3.8, 4.4]    | [-4.7, 6.3]   | [-2.7, 3.2]    | -1.1 to +1.2     |              6 |                  3 | 33.0 28.3 30.6 34.3 25.7 26.4 |
| DSRL         | eval_s100_n12_ent   | Paper entropy − his entropy (rec. reward)      | rec. seeds, his entropy | 108 |   27.4 |        29.7 |         4 |       3 |                53.2 | -2.3 [-6.2, 1.8]    | [-9.6, 6.7]   | [-4.8, 0.2]    | -3.8 to -1.3     |              4 |                  1 | 33.0 24.0 25.3                |
| Lost rounds  | eval_s100_n12_b15   | ±1.5 his reward, 2 full seeds (s3, s5)         | v4                      |  72 |   24.3 |        29.4 |         0 |       4 |                42.7 | -5.1 [-11.1, 1.4]   | [-12.4, 2.1]  | [-9.0, -1.3]   | -7.3 to -3.7     |              4 |                  0 | 23.8 24.9                     |
| Lost rounds  | eval_s100_n12_b15   | ±1.5 his reward, 4 seeds that lost a round     | v4                      | 144 |   22.1 |        29.4 |         0 |       2 |                65.3 | -7.4 [-14.1, -1.0]  | [-16.1, 0.2]  | [-11.2, -3.9]  | -9.0 to -5.0     |              3 |                  0 | 25.2 24.3 15.2 23.6           |
| Lost rounds  | eval_s100_n12_b15   | 4 that lost a round − 2 full                   | 2 full seeds            | 144 |   22.1 |        24.3 |         0 |       2 |                65.3 | -2.3 [-7.5, 2.7]    | [-10.6, 4.9]  | [-4.6, -0.2]   | -3.3 to -0.7     |              5 |                  1 | 25.2 24.3 15.2 23.6           |
| Lost rounds  | eval_s100_n12_rec   | ±1.5 his reward, 2 full seeds (s3, s5), re-run | v4                      |  72 |   23   |        30.9 |         0 |       6 |                49.9 | -7.9 [-15.0, -1.0]  | [-18.5, -0.7] | [-12.6, -3.4]  | -9.7 to -6.0     |              3 |                  0 | 20.2 25.9                     |
| Lost rounds  | eval_s100_n12_rec   | ±1.5 his reward, 4 that lost a round, re-run   | v4                      | 144 |   23.2 |        30.9 |         0 |       1 |                65.2 | -7.7 [-13.7, -2.3]  | [-15.3, -1.2] | [-11.8, -3.2]  | -8.9 to -5.4     |              4 |                  0 | 26.5 23.8 18.3 24.1           |
| Lost rounds  | eval_s100_n12_rec   | rec. reward, 4 full seeds (s0, s3, s4, s5)     | v4                      | 144 |   27.7 |        30.9 |         6 |       0 |                47.7 | -3.1 [-7.1, 0.5]    | [-8.3, 2.2]   | [-7.7, 1.6]    | -3.9 to -1.9     |              6 |                  0 | 29.0 29.6 24.8 27.6           |
| Lost rounds  | eval_s100_n12_rec   | rec. reward, 2 that lost rounds (s1, s2)       | v4                      |  72 |   30.5 |        30.9 |         2 |       1 |                38.1 | -0.4 [-5.7, 5.1]    | [-6.4, 7.2]   | [-5.3, 4.4]    | -2.1 to +1.4     |              3 |                  1 | 28.8 32.3                     |

Test-retest (same boards, separate batches):

| batch               | checkpoint            |   n |   mean |   correct |   wrong |
|:--------------------|:----------------------|----:|-------:|----------:|--------:|
| eval_s100           | xvla-aic-v4           |  36 |  26.86 |         0 |       1 |
| eval_s100           | xvla-recap-v1         |  36 |  26.21 |         0 |       2 |
| eval_s100           | dsrl-xvla-b1.5-nov15  |  36 |  35.39 |         2 |       1 |
| eval_s100_n12_b15   | xvla-aic-v4           |  36 |  29.41 |         1 |       0 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-nov15  |  36 |  31.32 |         0 |       0 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s0     |  36 |  25.18 |         0 |       0 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s1     |  36 |  24.3  |         0 |       0 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s2     |  36 |  15.15 |         0 |       2 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s3     |  36 |  23.75 |         0 |       4 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s4     |  36 |  23.6  |         0 |       0 |
| eval_s100_n12_b15   | dsrl-xvla-b1.5-s5     |  36 |  24.92 |         0 |       0 |
| eval_s100_n12_rec   | xvla-aic-v4           |  36 |  30.88 |         1 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s0     |  36 |  26.55 |         0 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s1     |  36 |  23.8  |         0 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s2     |  36 |  18.3  |         0 |       1 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s3     |  36 |  20.15 |         0 |       6 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s4     |  36 |  24.11 |         0 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-s5     |  36 |  25.85 |         0 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s0 |  36 |  28.98 |         3 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s1 |  36 |  28.77 |         0 |       1 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s2 |  36 |  32.26 |         2 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s3 |  36 |  29.61 |         3 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s4 |  36 |  24.81 |         0 |       0 |
| eval_s100_n12_rec   | dsrl-xvla-b1.5-rec-s5 |  36 |  27.58 |         0 |       0 |
| eval_s100_n12_repro | xvla-aic-v4           |  36 |  29.94 |         1 |       1 |
| eval_s100_n12_repro | xvla-recap-v1         |  36 |  30.93 |         1 |       1 |
| eval_s100_n12_ent   | xvla-aic-v4           |  36 |  29.54 |         0 |       0 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s0 |  36 |  33.03 |         4 |       1 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s1 |  36 |  28.32 |         0 |       1 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s2 |  36 |  30.64 |         1 |       0 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s3 |  36 |  34.34 |         3 |       1 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s4 |  36 |  25.67 |         0 |       0 |
| eval_s100_n12_ent   | dsrl-xvla-b1.5-rec-s5 |  36 |  26.4  |         0 |       0 |
