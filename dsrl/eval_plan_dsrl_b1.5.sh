# Eval plan for the ±1.5 6-seed run (dsrl/PREREG_b1.5.md, amendment 1, 2026-11-18): the 6 seeds, the base xvla-aic-v4
# and the Nov 15 agent, all in ONE eval batch, 3 runs each, on eval/eval_s100_n12_b15.yaml (a byte-identical copy of
# eval_s100_n12.yaml under a new name, so these runs get their own folders and don't skip/overwrite the old ones).
EVAL_CONFIG="$HERE/eval/eval_s100_n12_b15.yaml"
EVAL_FIRST="xvla-aic-v4"
EVAL_LAST="dsrl-xvla-b1.5-nov15"
