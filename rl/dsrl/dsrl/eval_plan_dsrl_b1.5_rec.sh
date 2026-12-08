# Eval plan for the recommended-reward run (dsrl/PREREG_rec.md), read by dsrl/run_dsrl.sh: base first, the 6 rec
# seeds, then the 6 ±1.5 seeds trained with his reward, re-run in the same batch for the paired comparison.
EVAL_CONFIG="$HERE/eval/eval_s100_n12_rec.yaml"; EVAL_FIRST="xvla-aic-v4"
EVAL_LAST="dsrl-xvla-b1.5-s0 dsrl-xvla-b1.5-s1 dsrl-xvla-b1.5-s2 dsrl-xvla-b1.5-s3 dsrl-xvla-b1.5-s4 dsrl-xvla-b1.5-s5"
