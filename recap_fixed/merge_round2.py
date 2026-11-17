#!/usr/bin/env python3
"""Round-2 Recap dataset: round-1 data (585 demos + 360 rollouts) + round-2 rollouts, both with fixed labels.

Both inputs come from relabel_recap.py run with the SAME value function (fitted on every recorded rollout, both
rounds), so the advantage threshold is shared. Merged with LeRobot's aggregate_datasets (task indices remapped,
stats aggregated). Run in the LeRobot venv:

    ~/eee598-aic/external/lerobot/.venv/bin/python recap_fixed/merge_round2.py \
        ~/aic_data/hf/aic-recap-fixed-r2a ~/aic_data/hf/aic-r2-fixed --out ~/aic_data/hf/aic-recap-fixed-r2
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from lerobot.datasets.aggregate import aggregate_datasets


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("srcs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    aggregate_datasets(repo_ids=[f"local/{p.name}" for p in a.srcs], aggr_repo_id=f"local/{a.out.name}",
                       roots=a.srcs, aggr_root=a.out)
    info = json.loads((a.out / "meta/info.json").read_text())
    tasks = pd.read_parquet(a.out / "meta/tasks.parquet")
    data = pd.concat(pd.read_parquet(f) for f in sorted((a.out / "data").rglob("*.parquet")))
    pos = data["task_index"].map(dict(zip(tasks["task_index"], tasks.index))).str.endswith("Advantage: positive")
    print(f"{a.out}: {info['total_episodes']} episodes, {info['total_frames']} frames, "
          f"{len(tasks)} tasks, positive frames {int(pos.sum())} / {len(pos)}")


if __name__ == "__main__":
    main()
