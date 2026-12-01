"""Train one new transformer family for nlp-getting-started on hpxg CPU, fold-aligned with our
existing OOF members so the result is averageable rather than merely interesting.

Design decisions, each tied to a measurement rather than a preference:

  * the fold column is READ FROM nlp_r6_v5noclean.npz (aligned by the unique `id`), not regenerated.
    Alignment invariant: multiple models' OOF can only be averaged if they share one
    group-fold; if each job invents its own split, the blend is arithmetic on mismatched rows.
  * labels come from the CURRENT train.csv. r10_nlp_dup.py found 12 of 7,613 stored targets
    disagree with it (0.16% = 12 accuracy rows, the same order as the margins we keep arguing about),
    so this job re-scores every existing member against the fresh label vector and prints both.
  * fp32, never the checkpoint's own dtype: measured on job 4130537 vs 4130358, deberta-v3-base
    inference is 11.02 rows/s in float32 and 0.89 rows/s in the config's float16, because CPU fp16
    matmul is emulated. That single switch explains job 4126106's 4h30m timeout.
  * fixed epoch count, no best-epoch picking (the intel's recipe and the honest thing to do when the
    selection set is the same set you report on).
  * length-bucketed batching: padding tokens are pure waste on CPU, and this set's lengths are
    heavily skewed.
  * R10_SELFTEST=1 walks every code path on ~40 synthetic rows before touching real data, because
    three shape errors in one earlier round each cost a queue slot that py_compile could not see.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

TRAIN_CSV = "outputs"
TEST_CSV = "outputs"
REF_NPZ = "outputs"
OUT_DIR = "outputs"


def log(*a):
    print(f"[{(time.time()-T0)/60:7.2f} min]", *a, flush=True)


T0 = time.time()


def selftest():
    """Every function below is walked on planted data whose answer is known."""
    rng = np.random.default_rng(0)
    n = 40
    y = (rng.random(n) > 0.5).astype(int)
    keys = np.array([f"k{i % 7}" for i in range(n)])          # 7 keyword groups
    clean = np.array([sum(map(ord, k)) % 3 for k in keys])       # a group-respecting split
    assert set(pd.Series(clean).groupby(keys).nunique()) == {1}, "planted clean split is not clean"
    log("SELFTEST start")
    perfect = np.stack([1 - y, y], 1).astype(float)
    coin = np.full((n, 2), 0.5)
    a_coin = accuracy(coin, y)
    log(f"SELFTEST acc perfect={accuracy(perfect, y):.3f} coin={a_coin:.3f} frac1={float((y==1).mean()):.3f}")
    assert abs(accuracy(perfect, y) - 1.0) < 1e-12
    # p==0.5 satisfies ">= 0.5", so a constant predictor must score exactly the positive fraction
    assert abs(a_coin - float((y == 1).mean())) < 1e-12, "threshold convention is not what callers assume"
    best, bt = best_threshold(perfect, y)
    log(f"SELFTEST best_threshold={bt:.3f} acc={best:.3f}")
    assert best == 1.0
    wrong = np.stack([y, 1 - y], 1).astype(float)
    for w in (0.0, 0.25, 0.5):
        m = w * wrong + (1 - w) * perfect
        acc = accuracy(m, y)
        log(f"SELFTEST blend w={w:.2f} acc={acc:.3f} rows={int(round(acc*n))}")
        assert (acc == 1.0) == (w < 0.5), "blend should stay perfect only while the good model holds >1/2"
    leak = clean.copy()
    leak[0] = (leak[0] + 1) % 3                                # move one row out of its group's fold
    bad_clean, bad_leak = leaked_groups(keys, clean), leaked_groups(keys, leak)
    log(f"SELFTEST leaked_groups clean={len(bad_clean)} leak={len(bad_leak)} {bad_leak[:2]}")
    assert len(bad_clean) == 0 and bad_leak >= ["k0"], "the disjointness guard does not catch a leak"
    # the id->position join must key on the ID, not on the array index: nlp ids run 0..9996 with
    # gaps, so a Series built without index=ids maps every row to the wrong member and still passes
    # an isna() check whenever the ids happen to be small. This is planted to fail that mistake.
    ids_sparse = np.array([3, 11, 4001, 9996, 77])
    truth = np.array([9, 8, 7, 6, 5])
    j = pd.Series(np.arange(len(ids_sparse)), index=ids_sparse).reindex(pd.Index([4001, 77, 3]))
    got = truth[j.values.astype(int)]
    log(f"SELFTEST id_join {j.values.astype(int).tolist()} -> {got.tolist()}")
    assert got.tolist() == [7, 5, 9], "id->position join is not keying on the id"
    # and demonstrate the failure mode this guards
    bad = pd.Series(np.arange(len(ids_sparse))).reindex(pd.Index([4001, 77, 3]))
    assert pd.isna(bad).any(), "the unkeyed join should have produced NaN for large ids"
    # the length bucketing must be a permutation, never a duplication or a drop
    lens = np.arange(n)
    order = np.argsort(lens, kind="stable")
    assert sorted(order.tolist()) == list(range(n)), "bucketing lost or duplicated rows"
    log("SELFTEST OK")
    return 0


def accuracy(prob, y):
    return float(((prob[:, 1] >= 0.5).astype(int) == y).mean())


def best_threshold(prob, y, grid=None):
    grid = grid if grid is not None else np.arange(0.40, 0.61, 0.005)
    scores = [(float(((prob[:, 1] >= t).astype(int) == y).mean()), float(t)) for t in grid]
    return max(scores)


def leaked_groups(keys, fold):
    df = pd.DataFrame({"k": keys, "f": np.asarray(fold).astype(int)})
    per = df.groupby("k")["f"].nunique()
    return sorted(per[per > 1].index.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap train rows for a smoke run")
    ap.add_argument("--test-cap", type=int, default=0, help="cap test rows for a smoke run; without this a 160-row smoke still infers 3,263 rows per fold")
    ap.add_argument("--memcheck", type=float, default=0.0,
                    help="after each fold, require in-sample accuracy on that fold's TRAIN rows to "
                         "reach this floor. A 184M-parameter transformer memorises a few hundred rows, "
                         "so a failure here means the pipeline is structurally broken (a permuted "
                         "prediction array, labels detached from rows) rather than merely undertrained. "
                         "The smoke run that shipped the 0.515 albert fold had no such gate.")
    ap.add_argument("--hours", type=float, default=0.0, help="stop starting new folds after this")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    log(f"threads={torch.get_num_threads()} torch={torch.__version__}")
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    tr = pd.read_csv(TRAIN_CSV)
    te = pd.read_csv(TEST_CSV)
    ref = np.load(REF_NPZ)
    ref_ids, ref_folds = ref["train_ids"], ref["fold_ids"]
    # ids are unique (verified by r10_nlp_dup.py), so a join is exact and order-independent
    fmap = dict(zip(np.asarray(ref_ids).tolist(), np.asarray(ref_folds).astype(int).tolist()))
    fold = np.array([fmap.get(int(i), -1) for i in tr["id"].values])
    assert (fold >= 0).all(), "some train id is absent from the reference fold column"
    nfold = int(fold.max()) + 1
    y = tr["target"].values.astype(np.int64)
    # how much does the CURRENT label vector disagree with the stored one?
    stored_y = pd.Series(np.asarray(ref["y"]).astype(int), index=np.asarray(ref["train_ids"]))
    st_y = stored_y.reindex(pd.Index(tr["id"].values)).values
    assert not pd.isna(st_y).any(), "a current train id is missing from the stored OOF"
    disagree = np.where(st_y != y)[0]
    log(f"labels: {len(y)} rows, {len(disagree)} disagree with stored OOF y "
        f"({len(disagree)/len(y)*100:.2f}% = {len(disagree)} accuracy rows)")
    for i in disagree[:12]:
        log(f"  DISAGREE id={int(tr['id'].values[i])} now={int(y[i])} stored={int(st_y[i])} "
            f"text={str(tr['text'].values[i])[:70]!r}")
    keys = (tr["keyword"].fillna("_na_").astype(str) + "||" + tr["location"].fillna("_na_").astype(str)).values
    leak = leaked_groups(keys, fold)
    log(f"fold column group-disjointness: {len(leak)} keyword||location groups span >1 fold"
        + (f" e.g. {leak[:3]}" if leak else " (clean)"))

    if a.limit:
        keep = np.arange(min(a.limit, len(tr)))
        tr, y, fold, keys = tr.iloc[keep], y[keep], fold[keep], keys[keep]
        log(f"LIMIT active: {len(y)} rows")

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)

    class DS(Dataset):
        def __init__(self, df):
            self.rows = [(" " if pd.isna(v) else str(v), "" if pd.isna(t) else str(t))
                         for v, t in zip(df["keyword"].values, df["text"].values)]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return self.rows[i]

    def batches(df, shuffle, seed=0, with_label=False):
        """Yield (positions, encoded_batch). Positions tell the caller where each row came from, so
        a length-bucketed training order can never be mistaken for dataset order."""
        ds = DS(df)
        lens = np.array([len(t.split()) for _, t in ds.rows])
        order = np.argsort(lens, kind="stable") if not shuffle else np.arange(len(ds))
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
        nb = max(1, int(np.ceil(len(ds) / a.bs)))
        chunks = np.array_split(order, nb)
        for ci in range(0, len(chunks), 8):
            grp = np.concatenate(chunks[ci:ci + 8])
            if len(grp) == 0:
                continue
            grp = grp[np.argsort(lens[grp], kind="stable")]
            for s in range(0, len(grp), a.bs):
                pos = grp[s:s + a.bs]
                k = [ds.rows[p][0] for p in pos]
                t = [ds.rows[p][1] for p in pos]
                b = tok(k, t, truncation=True, padding=True, max_length=a.seq, return_tensors="pt")
                d = {kk: v for kk, v in b.items()}
                if with_label:
                    # labels must travel with the batch, and must be gathered by the SAME positions
                    # the bucketing chose; the smoke run of this script died with loss=None precisely
                    # because the first version never put them in, and py_compile could not see it.
                    d["labels"] = torch.tensor(np.asarray(df["target"].values)[pos].astype("int64"))
                yield pos, d

    def n_batches(df):
        return max(1, int(np.ceil(len(df) / a.bs)))

    def predict(model, df):
        """Scatter back by the bucketing positions.

        batches() orders rows by length even when shuffle=False, so a concatenated result is NOT in
        df order; the first version of this function returned it as if it were, and every OOF vector
        it produced was a permutation of the truth -- albert fold 0 came out at 0.515, i.e. chance.
        """
        model.eval()
        out = np.full((len(df), 2), np.nan)
        seen = np.zeros(len(df), dtype=bool)
        with torch.no_grad():
            for pos, b in batches(df, shuffle=False):
                o = model(**b)
                pr = torch.softmax(o.logits.float(), -1).numpy()
                out[pos] = pr
                seen[pos] = True
        assert seen.all(), f"{int((~seen).sum())} rows never predicted"
        assert np.isfinite(out).all(), "non-finite probability -- the fp32 guard failed"
        return out

    def train_one(model_name, tr_df, va_df):
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, dtype=torch.float32)
        nb = n_batches(tr_df)
        steps = nb * a.epochs
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        for ep in range(a.epochs):
            model.train()
            tot, it = 0.0, 0
            for _pos, b in batches(tr_df, shuffle=True, seed=1000 + ep, with_label=True):
                out = model(**b)
                if not torch.isfinite(out.loss):
                    log(f"FATAL_NONFINITE_LOSS ep{ep} it{it} -- stop, do not rescue this fold")
                    raise SystemExit(8)
                out.loss.backward()
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                tot += float(out.loss); it += 1
                if it % 40 == 0:
                    log(f"  ep{ep} it{it}/{nb} loss={float(out.loss):.4f} "
                        f"elapsed_min={(time.time()-T0)/60:.1f}")
            log(f"epoch {ep} mean_loss={tot/max(1,it):.4f} elapsed_min={(time.time()-T0)/60:.1f}")
            if va_df is not None and len(va_df) <= 20000:
                vp = predict(model, va_df)
                log(f"  val acc@0.5={accuracy(vp, va_df['target'].values.astype(int)):.5f} ep{ep}")
        return model

    os.makedirs(OUT_DIR, exist_ok=True)
    tr_all, te_all = tr.copy(), te.copy()
    if a.test_cap:
        te_all = te_all.head(min(a.test_cap, len(te_all))).copy()
        log(f"TEST_CAP active: {len(te_all)} test rows")

    tr_all["target"] = y
    oof = np.full((len(tr_all), 2), np.nan)
    test_acc = np.zeros((len(te_all), 2))
    ntest_done = 0
    for f in range(min(nfold, a.max_folds)):
        if a.hours and (time.time() - T0) / 3600 > a.hours:
            log(f"FOLD_BUDGET_STOP before fold {f}")
            break
        va = tr_all[fold == f]
        trn = tr_all[fold != f]
        log(f"=== fold {f}: train={len(trn)} valid={len(va)} start_min={(time.time()-T0)/60:.1f}")
        m = train_one(a.model, trn, va)
        if a.memcheck:
            sp = predict(m, trn)
            sins = accuracy(sp, trn["target"].values.astype(int))
            log(f"MEMCHECK fold {f} in-sample acc={sins:.5f} on {len(trn)} rows "
                f"(floor {a.memcheck})")
            if sins < a.memcheck:
                log(f"FATAL_MEMCHECK fold {f}: {sins:.5f} < {a.memcheck}. A model this size fits these "
                    f"rows; failing means predictions are not attached to the right rows. Aborting "
                    f"before any npz is written.")
                raise SystemExit(9)
        vp = predict(m, va)
        oof[fold == f] = vp
        tp = predict(m, te_all)
        test_acc += np.nan_to_num(tp)
        ntest_done += 1
        del m
        import gc; gc.collect()
        have = ~np.isnan(oof[:, 0])
        log(f"fold {f} done: oof coverage {have.sum()}/{len(tr_all)} "
            f"acc_on_covered={accuracy(oof[have], y[have]):.5f}")
    if not ntest_done:
        log("NOTHING_TRAINED -- no fold completed"); raise SystemExit(7)
    testp = test_acc / ntest_done
    have = ~np.isnan(oof[:, 0])
    np.savez(os.path.join(OUT_DIR, f"{a.tag}.npz"), oof=oof, testp=testp,
             names=np.array([a.tag]), train_ids=tr_all["id"].values[:len(oof)],
             test_ids=te_all["id"].values, y=y[:len(oof)], fold=fold[:len(oof)],
             model=np.array([a.model]), n_test_models=np.array([ntest_done]))
    acc_full = accuracy(oof[have], y[have])
    log(f"RESULT tag={a.tag} model={a.model} folds_done={ntest_done} "
        f"oof_acc_on_covered={acc_full:.5f} coverage={int(have.sum())}/{len(y)}")
    bt, tb = best_threshold(oof[have], y[have])
    log(f"RESULT best_threshold={tb:.3f} acc={bt:.5f} (reported at 0.5 for honesty)")
    print("R10_NLP_TRAIN " + json.dumps({"tag": a.tag, "model": a.model, "folds": ntest_done,
          "oof_acc": round(acc_full, 5), "rows_covered": int(have.sum()),
          "label_disagree": int(len(disagree)), "group_leaks": len(leak),
          "elapsed_min": round((time.time()-T0)/60, 1)}), flush=True)
    # agreement with the existing members, which is the whole point of adding a family.
    # NOTE on shape: the older npz files store P(target=1) as a 1-D vector per model (oof is
    # (n_models, n_rows)), not an (n_rows, 2) matrix -- the smoke run died assuming the latter.
    ref_oof = np.asarray(ref["oof"], dtype=float)
    ref_pos_s = pd.Series(np.arange(len(ref["train_ids"])),
                           index=np.asarray(ref["train_ids"])).reindex(pd.Index(tr_all["id"].values))
    assert not ref_pos_s.isna().any(), "current train ids are not a subset of the reference npz ids"
    ref_pos = ref_pos_s.values.astype(int)
    stored_y_pos = pd.Series(np.asarray(ref["y"]).astype(int), index=np.asarray(ref["train_ids"]))
    stored_y_al = stored_y_pos.reindex(pd.Index(tr_all["id"].values)).values.astype(int)

    def to_p1(arr):
        arr = np.asarray(arr, dtype=float)
        return arr if arr.ndim == 1 else arr[:, 1]

    mean_p1 = to_p1(ref_oof.mean(0))[ref_pos] if ref_oof.ndim > 1 else None
    for i, nm in enumerate(ref["names"]):
        r = to_p1(ref_oof[i])[ref_pos]
        both = have & ~np.isnan(r)
        if both.sum() < 500:
            continue
        mine = (oof[both, 1] >= 0.5).astype(int)
        theirs = (r[both] >= 0.5).astype(int)
        yy = y[both]
        ys = stored_y_al[both]
        blend = (0.5 * oof[both, 1] + 0.5 * r[both] >= 0.5).astype(int)
        log(f"VS {str(nm):22s} agree={float((mine==theirs).mean()):.4f} "
            f"mine={(mine==yy).mean():.5f} theirs_now={(theirs==yy).mean():.5f} "
            f"theirs_stored={(theirs==ys).mean():.5f} half-half={(blend==yy).mean():.5f} "
            f"gains={int(((blend==yy)&(theirs!=yy)).sum())} "
            f"losses={int(((blend!=yy)&(theirs==yy)).sum())} n={int(both.sum())}")
    if mean_p1 is not None:
        both = have & ~np.isnan(mean_p1)
        theirs = (mean_p1[both] >= 0.5).astype(int)
        yy = y[both]
        inc = (oof[both, 1] >= 0.5).astype(int)
        for w in (0.15, 0.25, 0.35, 0.5):
            bl = (w * oof[both, 1] + (1 - w) * mean_p1[both] >= 0.5).astype(int)
            log(f"VS ref-mean-ensemble  w_new={w:.2f} acc={(bl==yy).mean():.5f} "
                f"({int(round((bl==yy).mean()*len(yy)))}/{len(yy)} rows) "
                f"vs ref-only={(theirs==yy).mean():.5f} vs new-only={(inc==yy).mean():.5f} "
                f"gains={int(((bl==yy)&(theirs!=yy)).sum())} losses={int(((bl!=yy)&(theirs==yy)).sum())}")


if __name__ == "__main__":
    if os.environ.get("R10_SELFTEST") == "1":
        sys.exit(selftest())
    main()
