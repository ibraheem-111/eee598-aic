# Eval plan for DSRL ±1.5, recommended reward, paper entropy setting (README.md, Pre-registrations 2026-11-21 pre-registration),
# read by dsrl/run_dsrl.sh: base first, the 3 new seeds, then the 6 recommended-reward seeds with his SAC setting
# (secondary comparison, same batch). Byte-identical copy of eval_s100_n12.yaml so the runs get their own folders.
EVAL_CONFIG="$HERE/eval/eval_s100_n12_ent.yaml"; EVAL_FIRST="xvla-aic-v4"
EVAL_LAST="dsrl-xvla-b1.5-rec-s0 dsrl-xvla-b1.5-rec-s1 dsrl-xvla-b1.5-rec-s2 dsrl-xvla-b1.5-rec-s3 dsrl-xvla-b1.5-rec-s4 dsrl-xvla-b1.5-rec-s5"
