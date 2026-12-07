#!/usr/bin/env python3
"""DSRL noise-sensitivity sweep: how far can X-VLA's flow-matching start noise move the executed action chunk?

DSRL (server.py --rl-mode noise) steers X-VLA only through the 30x20 start noise of its flow-matching head; the
actor's tanh output is scaled to +-bound (1.5 in the Nov 15 run). If the actions barely change with the noise, DSRL
has nothing to steer. No simulator: X-VLA runs on ~200 CheatCode demo frames (aic-cheatcode-v4-xvla), 32 noise
samples per frame, in one batched forward pass per frame and condition.

Noise conditions (per element of the 30x20 noise):
  gauss s  : s * N(0, 1), s in {0, 1, 1.5, 3, 5}; s = 1 is X-VLA's ordinary sampling, s = 0 a single output
  box b    : Uniform[-b, b], b in {1.5, 3, 5}: the set a bounded DSRL actor can reach
Executed motion, as RunResidualRL runs it: the first 10 actions (1 s at 10 Hz), linear twist in base_link clipped
to 6 cm/s (contract.clip_twist), summed x 0.1 s -> displacement (mm). Ports insert along base z, so lateral = x/y,
axial = z. Spread across the 32 samples per frame: std per axis, lateral std sqrt(sx^2 + sy^2), and the lateral
range (largest pairwise x/y distance).

    external/lerobot/.venv/bin/python noise_sweep.py --ckpt $AIC_ROOT/outputs/train/xvla-aic-v4 \
        --data $AIC_DATA/hf/aic-cheatcode-v4-xvla --out reward_analysis/results/noise_sweep_xvla-aic-v4.csv
"""

import os
import argparse
import json
import sys
import time
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

import numpy as np
import torch

AIC = AIC_ROOT
sys.path.insert(0, str(AIC / "policy"))
from aic_smolvla import contract  # noqa: E402
from aic_smolvla.server import SmolVLAServer  # noqa: E402

CONDS = [("gauss", 0.0), ("gauss", 1.0), ("gauss", 1.5), ("gauss", 3.0), ("gauss", 5.0),
         ("box", 1.5), ("box", 3.0), ("box", 5.0)]
EXEC, DT, MAX_LIN = 10, 0.1, 0.06


def expand(batch, n):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v) and v.shape[:1] == (1,):
            out[k] = v.expand(n, *v.shape[1:]).contiguous()
        elif isinstance(v, list) and len(v) == 1:
            out[k] = v * n
        else:
            out[k] = v
    return out


def displacement(chunk):
    """(n, 30, 6) actions -> (n, 3) executed displacement in m (first EXEC actions, clipped like the robot does)."""
    lin = chunk[:, :EXEC, :3]
    norm = np.linalg.norm(lin, axis=-1, keepdims=True)
    lin = np.where(norm > MAX_LIN, lin * MAX_LIN / np.maximum(norm, 1e-12), lin)
    return lin.sum(1) * DT, float((norm > MAX_LIN).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.utils import prepare_observation_for_inference

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    ds = LeRobotDataset(f"local/{Path(a.data).name}", root=a.data)
    eps = rng.choice(ds.num_episodes, size=a.frames, replace=ds.num_episodes < a.frames)
    picks = []
    for e in eps:   # one random frame per episode, anywhere in the approach (not the final 10 rest frames)
        lo, hi = int(ds.meta.episodes[int(e)]["dataset_from_index"]), int(ds.meta.episodes[int(e)]["dataset_to_index"])
        picks.append((int(e), int(rng.integers(lo, max(lo + 1, hi - 10)))))

    srv = SmolVLAServer(a.ckpt)
    pol, cfg = srv.policy, srv.cfg
    import lerobot.policies.xvla.modeling_xvla as mx
    real_randn = mx.torch.randn
    n, shape = a.samples, (a.samples, cfg.chunk_size, cfg.max_action_dim)
    rows, t0 = [], time.time()
    for fi, (e, idx) in enumerate(picks):
        it = ds[idx]
        st = it["observation.state"].numpy()
        obs = {"images": {c: (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                          for c in contract.CAMERAS},
               "state": st[:13], "wrench": st[13:19]}
        task = srv.prompt_for(it["task"], None)
        raw = {f"observation.images.{c}": obs["images"][c] for c in contract.CAMERAS}
        raw["observation.state"] = st[:19].astype(np.float32)
        b1 = srv.preprocessor(prepare_observation_for_inference(raw, srv.device, task=task, robot_type="aic_ur5e"))
        batch = expand(b1, n)
        for kind, s in CONDS:
            g = torch.Generator(device="cpu").manual_seed(a.seed * 100003 + fi * 101 + int(10 * s) + (kind == "box"))
            if kind == "gauss":
                noise = s * torch.randn(shape, generator=g)
            else:
                noise = (torch.rand(shape, generator=g) * 2 - 1) * s
            noise = noise.to(srv.device)

            def fixed(*sh, device=None, dtype=None, **kw):
                sh = sh[0] if len(sh) == 1 and isinstance(sh[0], (tuple, list, torch.Size)) else sh
                if tuple(sh) != tuple(noise.shape):
                    return real_randn(*sh, device=device, dtype=dtype, **kw)
                return noise.to(device=device or noise.device, dtype=dtype or noise.dtype)

            mx.torch.randn = fixed
            try:
                with torch.no_grad():
                    pol.reset()
                    chunk = pol.predict_action_chunk(batch)
            finally:
                mx.torch.randn = real_randn
            chunk = srv.postprocessor(chunk).float().cpu().numpy()[:, :, :contract.ACTION_DIM]
            disp, clipped = displacement(chunk)
            sd = disp.std(0) * 1000
            lat = disp[:, :2] * 1000
            lat_range = float(np.max(np.linalg.norm(lat[:, None] - lat[None], axis=-1)))
            full = chunk[:, :, :3].sum(1) * DT * 1000   # whole 3 s chunk, unclipped, for reference
            rows.append({"frame": fi, "episode": e, "index": idx, "kind": kind, "scale": s,
                         "sd_x_mm": sd[0], "sd_y_mm": sd[1], "sd_z_mm": sd[2],
                         "lateral_sd_mm": float(np.hypot(sd[0], sd[1])), "axial_sd_mm": float(sd[2]),
                         "lateral_range_mm": lat_range, "mean_step_mm": float(np.linalg.norm(disp.mean(0)) * 1000),
                         "clipped_frac": clipped, "lateral_sd_3s_mm": float(np.hypot(*full[:, :2].std(0))),
                         "axial_sd_3s_mm": float(full[:, 2].std())})
        if fi % 20 == 0:
            print(f"frame {fi}/{len(picks)}  {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out.with_name(a.out.stem + "_frames.csv"), index=False)
    summ = df.groupby(["kind", "scale"]).agg(
        frames=("frame", "nunique"),
        lateral_sd_mm_median=("lateral_sd_mm", "median"), lateral_sd_mm_p90=("lateral_sd_mm", lambda x: x.quantile(.9)),
        lateral_range_mm_median=("lateral_range_mm", "median"), lateral_range_mm_p90=("lateral_range_mm", lambda x: x.quantile(.9)),
        axial_sd_mm_median=("axial_sd_mm", "median"), axial_sd_mm_p90=("axial_sd_mm", lambda x: x.quantile(.9)),
        mean_step_mm_median=("mean_step_mm", "median"), clipped_frac_mean=("clipped_frac", "mean"),
        lateral_sd_3s_mm_median=("lateral_sd_3s_mm", "median")).reset_index()
    summ.insert(0, "checkpoint", Path(a.ckpt).name)
    summ.to_csv(a.out, index=False)
    (a.out.with_suffix(".json")).write_text(json.dumps({"ckpt": a.ckpt, "data": a.data, "frames": a.frames,
                                                        "samples": n, "seed": a.seed, "picks": picks}, indent=0))
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
