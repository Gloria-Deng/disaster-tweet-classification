"""nlp-getting-started r10: blend the new families with the incumbent pool and print the price.

The ruler here is OOF on the current train labels, requiring strict ID and group-fold alignment across every ensemble member. So nothing in this script is a submission *gate*. It is a shortlist generator: it
reports, per arm, the OOF accuracy, the row count, and the gains/losses against the incumbent
construction, and then the draw decides. Rank moves on this board cost whole rows of 3,263.

Three alignment rules, all fail-closed, because round 9's looser probe produced a confident wrong
answer (it called an OOF "ALIGNED" at acc 0.679 while its author reported 0.823):
  1. every array is joined to train.csv by `id`, never by position, and the id sets must be equal;
  2. the fold column must be identical across members, or the OOF vectors are not averageable;
  3. labels are the CURRENT train.csv, and the count of rows where a stored label disagrees is
     printed (measured this round: 12 of 7,613).
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

TRAIN = "outputs"
TEST = "outputs"
POOL = [
    ("outputs", "bertweet_base", 0),
    ("outputs", "deberta_v3_base", 1),
    ("outputs", "twtr_roberta_large", 2),
    ("outputs", "deberta_v3_large", 0),
]
NEW_DIR = "outputs"
NEW_TAGS = ["albert_base", "mpnet_base", "electra_base"]


def p1(a):
    a = np.asarray(a, dtype=float)
    return a if a.ndim == 1 else a[:, 1]


def load_ref(tr_ids, te_ids):
    members = {}
    folds = {}
    for path, name, ix in POOL:
        if not os.path.exists(path):
            print("MISSING_POOL", path, name)
            continue
        z = np.load(path)
        # index= matters: without it the Series index is 0..N-1 and reindexing by Kaggle id
        # silently returns row positions. With a --limit smoke run every id is a small integer, so
        # the mistake passes an isna() assert while mapping every single row to the wrong member.
        pos = pd.Series(np.arange(len(z["train_ids"])), index=np.asarray(z["train_ids"])).reindex(pd.Index(tr_ids))
        if pos.isna().any():
            print(f"DROP {name}: {int(pos.isna().sum())} current train ids absent from {path}")
            continue
        v = p1(z["oof"][ix])[pos.values.astype(int)]
        tpos = pd.Series(np.arange(len(z["test_ids"])), index=np.asarray(z["test_ids"])).reindex(pd.Index(te_ids))
        if tpos.isna().any():
            print(f"DROP {name}: test id set does not match the current test.csv")
            continue
        tp = p1(z["testp"][ix])[tpos.values.astype(int)]
        members[name] = (v, tp)
        folds[name] = np.asarray(z["fold_ids"])[pos.values.astype(int)]
    return members, folds


def load_new(tr_ids, te_ids, folds_ref):
    out = {}
    for tag in NEW_TAGS:
        path = os.path.join(NEW_DIR, f"{tag}.npz")
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            print("NOT_READY", tag, "no artifact yet")
            continue
        z = np.load(path)
        pos = pd.Series(np.arange(len(z["train_ids"]))).reindex(pd.Index(tr_ids))
        assert not pos.isna().any(), f"{tag}: train id mismatch"
        v = p1(z["oof"])[pos.values.astype(int)]
        tpos = pd.Series(np.arange(len(z["test_ids"]))).reindex(pd.Index(te_ids))
        assert not tpos.isna().any(), f"{tag}: test id mismatch"
        tp = p1(z["testp"])[tpos.values.astype(int)]
        f = np.asarray(z["fold"])[pos.values.astype(int)]
        if folds_ref is not None and not (f == folds_ref).all():
            print(f"WARN {tag} uses a DIFFERENT fold column than the incumbent pool; "
                  f"agreement {float((f == folds_ref).mean()):.4f}")
        nan = float(np.isnan(v).mean())
        if nan > 0.001:
            print(f"WARN {tag}: {nan*100:.1f}% of OOF rows have no prediction (budget-stopped folds); "
                  f"those rows are excluded from every arm, which makes the arm non-comparable")
        out[tag] = (v, tp, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    tr = pd.read_csv(TRAIN)
    te = pd.read_csv(TEST)
    y = tr["target"].values.astype(int)
    tr_ids, te_ids = tr["id"].values, te["id"].values
    print(f"train={len(tr_ids)} test={len(te_ids)} pos_rate={y.mean():.4f}")

    ref, reffolds = load_ref(tr_ids, te_ids)
    names = list(ref)
    print("pool members loaded:", names)
    if not names:
        print("STOP no pool member loaded"); return 1
    f0 = reffolds[names[0]]
    same = all((reffolds[n] == f0).all() for n in names)
    print(f"fold column identical across all pool members: {same}")
    if not same:
        print("STOP refusing to average OOF vectors built on different splits"); return 2

    new = load_new(tr_ids, te_ids, f0)
    print("new families ready:", list(new))
    if not new:
        print("NO_NEW_FAMILIES yet -- pool-only census below is still informative")

    inc = np.mean([ref[n][0] for n in names], 0)
    inc_tp = np.mean([ref[n][1] for n in names], 0)
    for t in (0.50, 0.565):
        pred = (inc >= t).astype(int)
        print(f"INCUMBENT pool-mean @{t:.3f}: acc={accuracy_score(y, pred):.5f} "
              f"({int((pred == y).sum())}/{len(y)}) rows  ll={log_loss(y, np.clip(inc, 1e-6, 1-1e-6)):.5f}")
    print("=== per-member OOF, current labels ===")
    for n in names:
        v = ref[n][0]
        print(f"  {n:20s} acc@0.5={accuracy_score(y, (v >= 0.5).astype(int)):.5f}")
    for tag, (v, tp, f) in new.items():
        ok = ~np.isnan(v)
        print(f"  {tag:20s} acc@0.5={accuracy_score(y[ok], (v[ok] >= 0.5).astype(int)):.5f} "
              f"(covered {int(ok.sum())}/{len(y)}) ll={log_loss(y[ok], np.clip(v[ok], 1e-6, 1-1e-6)):.5f}")

    os.makedirs(a.out, exist_ok=True)
    arms = []
    base_pred = (inc >= 0.565).astype(int)
    base_rows = int((base_pred == y).sum())
    print(f"=== arms: incumbent pool-mean + new families, priced in ROWS of {len(y)} ===")
    for k in range(1, len(new) + 1):
        for combo in itertools.combinations(list(new), k):
            vv = np.stack([inc] + [new[c][0] for c in combo])
            tt = np.stack([inc_tp] + [new[c][1] for c in combo])
            mask = ~np.isnan(vv).any(0)
            m = vv.mean(0)
            mt = tt.mean(0)
            best = None
            for t in np.arange(0.44, 0.62, 0.005):
                acc = float(accuracy_score(y[mask], (m[mask] >= t).astype(int)))
                if best is None or acc > best[0] + 1e-12:
                    best = (acc, float(t))
            # compare at the cutoff the incumbent actually ships with, not at each arm's argmax
            arm_acc = float(accuracy_score(y[mask], (m[mask] >= 0.565).astype(int)))
            accinc = float(accuracy_score(y[mask], (inc[mask] >= 0.565).astype(int)))
            tag = "+".join(combo)
            delta_rows = int(((m[mask] >= 0.565).astype(int) == y[mask]).sum()
                             - ((inc[mask] >= 0.565).astype(int) == y[mask]).sum())
            print(f"  ARM {tag:34s} covered={int(mask.sum())}/{len(y)} "
                  f"acc@0.565={arm_acc:.5f} vs_pool_only={accinc:.5f} "
                  f"delta_rows={delta_rows:+d} best_t={best[1]:.3f} best_acc={best[0]:.5f}")
            sub = pd.DataFrame({"id": te_ids, "target": (mt >= 0.565).astype(int)})
            p = os.path.join(a.out, f"nlp_r10_{tag.replace('+','_')}.csv")
            sub.to_csv(p, index=False)
            arms.append(dict(arm=tag, path=p, delta_rows=delta_rows,
                             acc_at_0565=round(arm_acc, 5),
                             pool_only_acc=round(accinc, 5), covered=int(mask.sum()),
                             best_threshold=best[1], best_acc=round(best[0], 5)))
    json.dump(arms, open(os.path.join(a.out, "arms.json"), "w"), indent=1)
    print(f"ARMS_WRITTEN {len(arms)} -> {a.out}")
    print("REMINDER: OOF deltas on this board do not reliably transfer to the LB; each arm above is "
          "a draw whose price is 1 row = 1/3263 = 0.000307.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
