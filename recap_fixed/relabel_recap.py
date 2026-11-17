#!/usr/bin/env python3
"""Recap dataset with fixed advantage labels: aic-recap-v2 (585 CheatCode demos + 360 X-VLA rollouts) relabelled.

Same method as Ibraheem's build_recap_dataset.py (copied next to this file): per 1 s chunk, discounted return G
(gamma 0.9 per chunk), value V(privileged state, progress, port type) cross-fitted over 5 folds of episodes,
advantage A = G - V, top 30% of chunks "positive". What changes:

  reward      the recommended reward (reward_analysis/reward_features.py, REPORT.md section 4): the scorer's own
              Tier 3 potential + force penalty + terminal Tier 2 bonuses + ALIGN (lateral alignment) and FAR
              (progress / d0) potentials. Wrong-port insertion = scorer's -12, correct = 75. Potentials are
              relative to the start distance d0, so returns no longer grow with d0 (checked below).
  insertions  only a correct-port insertion chunk is forced positive (was: any insertion); a wrong-port insertion
              chunk is forced negative.

Frames, actions, states and demo labels (all positive) are untouched: only each rollout frame's task text
("<prompt> Advantage: positive|negative") changes, so the videos are reused as hard links.
The value function also sees the 20 rollouts recorded without force/torque (no frames in the dataset), as before.

    .venv/bin/python recap_fixed/relabel_recap.py --src ~/aic_data/hf/aic-recap-v2 \
        --rollouts ~/aic_data/rollouts --out ~/aic_data/hf/aic-recap-fixed
Writes reward_analysis/results/recap_labels<tag>.csv (per chunk, old vs new) and prints the label counts.

Round 2 (2026-11-17): the raw demos aren't on the lab PC, so round-2 rollouts are built without demos
(build_recap_dataset.py --no-demos), both datasets are relabelled with one value function fitted on all rollouts
(--rollouts <dir> <dir> ...), and the two are merged (recap_fixed/merge_round2.py).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward_analysis"))
from reward_features import episode_features, insertion_kind, load_episode  # noqa: E402

POS, NEG = " Advantage: positive", " Advantage: negative"
N_DEMOS = 585


def cross_fit_value(X, G, ep_id, folds=5, seed=0):
    """Verbatim from build_recap_dataset.py."""
    rng = np.random.default_rng(seed)
    fold_of_ep = rng.integers(0, folds, ep_id.max() + 1)
    V = np.zeros_like(G)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    for f in range(folds):
        tr, te = fold_of_ep[ep_id] != f, fold_of_ep[ep_id] == f
        net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        xt, gt = torch.from_numpy(Xn[tr]), torch.from_numpy(G[tr])
        for _ in range(1500):
            idx = torch.randint(0, len(xt), (256,))
            loss = ((net(xt[idx]).squeeze(-1) - gt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            V[te] = net(torch.from_numpy(Xn[te])).squeeze(-1).numpy()
    return V


def discounted(r, terminal_last, gamma):
    g, acc = np.zeros(len(r)), 0.0
    for k in range(len(r) - 1, -1, -1):
        acc = r[k] + gamma * acc * (0.0 if terminal_last and k == len(r) - 1 else 1.0)
        g[k] = acc
    return g


def frame_chunks(d, steps):
    """build_recap_dataset.py's frame -> chunk mapping: (frame index, chunk index) of the frames it keeps."""
    z, c = np.load(d / "data.npz"), np.load(d / "rl_commands.npz")
    bounds = [s["sim_t"] for s in steps]
    out = []
    for i, ft in enumerate(z["sim_t"]):
        j = np.searchsorted(c["t"], ft, side="right") - 1
        k = int(np.searchsorted(bounds, ft, side="right"))
        if j >= 0 and k < len(steps):
            out.append((i, k))
    return out, np.concatenate([z["state"][:, :13], z["wrench"]], 1).astype(np.float32) if "wrench" in z.files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--positive-frac", type=float, default=0.3)
    ap.add_argument("--n-demos", type=int, default=N_DEMOS, help="leading demo episodes in --src (kept as is)")
    ap.add_argument("--tag", default="", help="suffix for the results files (round 2: _r2)")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)

    # ---- per-chunk table over all recorded rollouts (value function sees all of them) ----
    dirs = sorted({f.parent for r in a.rollouts for f in r.rglob("rl_steps.json")})
    eps, X, G_old, G_new, ep_id, rows = [], [], [], [], [], []
    for d in dirs:
        ep = load_episode(d)
        if not ep["steps"]:
            continue
        feat, epi = episode_features(ep)
        st, pt = ep["steps"], ep["summary"].get("port_type")
        kind = insertion_kind(ep["meta"])
        e = len(eps)
        eps.append({"dir": d, "steps": st, "kind": kind, "d0": ep["summary"]["d0"]})
        G_old += list(discounted(np.array([s["reward"] for s in st]), st[-1]["terminal"], a.gamma))
        G_new += list(discounted(np.array([r["reward_recommended"] for r in feat]), st[-1]["terminal"], a.gamma))
        for k in range(len(st)):
            prev = st[k - 1] if k else st[0]
            X.append(np.r_[prev["priv"], k / 60.0, float(pt == "sfp"), float(pt == "sc")])
            ep_id.append(e)
            last = k == len(st) - 1
            rows.append({"episode": d.name, "group": d.parent.parent.name, "chunk": k, "d0": ep["summary"]["d0"],
                         "old_ins": bool(last and st[k]["terminal"] and ep["summary"].get("inserted")),
                         "correct_ins": bool(last and kind == "correct"), "wrong_ins": bool(last and kind == "wrong"),
                         "lateral": feat[k]["lateral"], "reward_old": st[k]["reward"],
                         "reward_new": feat[k]["reward_recommended"]})
    X, ep_id = np.array(X, np.float32), np.array(ep_id)
    tab = pd.DataFrame(rows)
    for tag, G in (("old", np.array(G_old, np.float32)), ("new", np.array(G_new, np.float32))):
        V = cross_fit_value(X, G, ep_id)
        A = G - V
        thr = np.quantile(A, 1 - a.positive_frac)
        tab[f"G_{tag}"], tab[f"V_{tag}"], tab[f"A_{tag}"] = G, V, A
        tab[f"vcorr_{tag}"] = float(np.corrcoef(V, G)[0, 1])
        if tag == "old":   # Ibraheem's rule, recomputed here (his run's labels are read from the dataset below)
            tab["pos_old_recomputed"] = (A >= thr) | tab["old_ins"]
        else:
            tab["pos_new"] = ((A >= thr) | tab["correct_ins"]) & ~tab["wrong_ins"]

    # ---- match the dataset's rollout episodes to recorded folders by their state rows ----
    data = pd.read_parquet(a.src / "data/chunk-000/file-000.parquet")
    tasks = pd.read_parquet(a.src / "meta/tasks.parquet")
    task_text = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
    by_key = {}
    for e, ep in enumerate(eps):
        fc, S = frame_chunks(ep["dir"], ep["steps"])
        if S is None or not fc:
            continue
        key = (len(fc), tuple(np.round(S[fc[0][0]], 4)))
        by_key[key] = (e, fc)
    new_task_idx = data["task_index"].to_numpy().copy()
    new_texts, matched, frame_rows = dict(), 0, []
    text_to_idx = {}

    def idx_of(text):
        if text not in text_to_idx:
            text_to_idx[text] = len(text_to_idx)
        return text_to_idx[text]

    for e_idx, g in data.groupby("episode_index", sort=True):
        old_text = [task_text[int(t)] for t in g["task_index"]]
        if e_idx < a.n_demos:
            new_task_idx[g.index] = [idx_of(t) for t in old_text]
            continue
        S0 = np.round(np.asarray(g["observation.state"].iloc[0], np.float32), 4)
        hit = by_key.get((len(g), tuple(S0)))
        if hit is None:
            raise SystemExit(f"dataset episode {e_idx}: no recorded rollout with the same {len(g)} frames/state")
        e, fc = hit
        matched += 1
        ep_rows = tab.index[tab["episode"] == eps[e]["dir"].name]
        ep_rows = ep_rows[tab.loc[ep_rows, "group"] == eps[e]["dir"].parent.parent.name]
        lab = tab.loc[ep_rows, "pos_new"].to_numpy()
        prompt = old_text[0].replace(POS, "").replace(NEG, "")
        for (fi, k), row_i, ot in zip(fc, g.index, old_text):
            new_task_idx[row_i] = idx_of(prompt + (POS if lab[k] else NEG))
            frame_rows.append({"ep": e_idx, "chunk": k, "old_pos": ot.endswith(POS), "new_pos": bool(lab[k]),
                               "kind": eps[e]["kind"] or "none"})
    print(f"matched {matched} of {data['episode_index'].nunique() - a.n_demos} dataset rollouts to recorded folders")

    # ---- write the relabelled dataset (videos hard-linked) ----
    if a.out.exists():
        shutil.rmtree(a.out)
    shutil.copytree(a.src / "videos", a.out / "videos", copy_function=lambda s, d: Path(d).hardlink_to(s))
    (a.out / "data/chunk-000").mkdir(parents=True)
    (a.out / "meta/episodes/chunk-000").mkdir(parents=True)
    data["task_index"] = new_task_idx
    data.to_parquet(a.out / "data/chunk-000/file-000.parquet")
    inv = {i: t for t, i in text_to_idx.items()}
    pd.DataFrame({"task_index": list(inv)}, index=pd.Index([inv[i] for i in inv], name="task")).to_parquet(
        a.out / "meta/tasks.parquet")
    epm = pd.read_parquet(a.src / "meta/episodes/chunk-000/file-000.parquet")
    per_ep = data.groupby("episode_index")["task_index"].apply(lambda s: [inv[i] for i in dict.fromkeys(s)])
    epm["tasks"] = epm["episode_index"].map(per_ep)
    epm.to_parquet(a.out / "meta/episodes/chunk-000/file-000.parquet")
    info = json.loads((a.src / "meta/info.json").read_text())
    info["total_tasks"] = len(inv)
    (a.out / "meta/info.json").write_text(json.dumps(info, indent=4))
    shutil.copy(a.src / "meta/stats.json", a.out / "meta/stats.json")

    # ---- report ----
    fr = pd.DataFrame(frame_rows)
    out = HERE.parent / "reward_analysis/results"
    tab.drop(columns=["group"]).to_csv(out / f"recap_labels{a.tag}.csv", index=False)
    ins = tab[tab["old_ins"] | tab["correct_ins"] | tab["wrong_ins"]]
    epi = tab.groupby(["group", "episode"]).agg(d0=("d0", "first"), R_old=("reward_old", "sum"), R_new=("reward_new", "sum"))
    summary = {
        "rollouts (value fn)": len(eps), "chunks": len(tab), "dataset rollouts relabelled": matched,
        "value corr old / new": f"{tab['vcorr_old'].iloc[0]:.2f} / {tab['vcorr_new'].iloc[0]:.2f}",
        "insertion chunks: correct / wrong": f"{int(tab['correct_ins'].sum())} / {int(tab['wrong_ins'].sum())}",
        "old rule: insertion chunks forced positive": int(tab["old_ins"].sum()),
        "positive chunks old (recomputed) / new": f"{int(tab['pos_old_recomputed'].sum())} / {int(tab['pos_new'].sum())}",
        "dataset rollout frames positive old / new": f"{int(fr['old_pos'].sum())} / {int(fr['new_pos'].sum())} of {len(fr)}",
        "wrong-port episodes' frames positive old / new": f"{int(fr[fr.kind == 'wrong']['old_pos'].sum())} / "
                                                          f"{int(fr[fr.kind == 'wrong']['new_pos'].sum())} of {int((fr.kind == 'wrong').sum())}",
        "frames whose label flipped": int((fr["old_pos"] != fr["new_pos"]).sum()),
        "Spearman(episode return, d0) old / new": f"{epi['R_old'].corr(epi['d0'], method='spearman'):.2f} / "
                                                 f"{epi['R_new'].corr(epi['d0'], method='spearman'):.2f}",
        "median lateral offset of positive chunks old / new (cm)":
            f"{100 * tab.loc[tab.pos_old_recomputed, 'lateral'].median():.2f} / {100 * tab.loc[tab.pos_new, 'lateral'].median():.2f}",
    }
    (out / f"recap_labels_summary{a.tag}.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"  {k:52s} {v}")
    print(f"wrote {a.out} and {out / f'recap_labels{a.tag}.csv'}; insertion chunks:\n{ins[['episode', 'old_ins', 'correct_ins', 'wrong_ins']].to_string()}")


if __name__ == "__main__":
    main()
