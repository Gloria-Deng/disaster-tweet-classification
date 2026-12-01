"""Dual Word/Char TF-IDF + TruncatedSVD + Linear Stacking baseline for Disaster Tweets (F1)."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def build_text(df: pd.DataFrame) -> list[str]:
    kw = df["keyword"].fillna("none").astype(str)
    loc = df["location"].fillna("none").astype(str)
    txt = df["text"].fillna("").astype(str)
    return [f"kw:{k} loc:{l} | {t}" for k, l, t in zip(kw, loc, txt)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission_tfidf.csv"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    y = train["target"].to_numpy(dtype=np.int64)

    tr_s = build_text(train)
    te_s = build_text(test)

    wvec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
    cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True)

    X_tr_sp = hstack([wvec.fit_transform(tr_s), cvec.fit_transform(tr_s)]).tocsr()
    X_te_sp = hstack([wvec.transform(te_s), cvec.transform(te_s)]).tocsr()

    svd = TruncatedSVD(n_components=128, random_state=42)
    scaler = StandardScaler()
    X_tr = hstack([X_tr_sp, scaler.fit_transform(svd.fit_transform(X_tr_sp))]).tocsr()
    X_te = hstack([X_te_sp, scaler.transform(svd.transform(X_te_sp))]).tocsr()

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros(len(train), dtype=np.float64)
    preds = np.zeros(len(test), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_tr, y):
        clf = LogisticRegression(C=2.0, max_iter=500)
        clf.fit(X_tr[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])[:, 1]
        preds += clf.predict_proba(X_te)[:, 1] / args.folds

    best_t, best_f1 = 0.5, 0.0
    for th in np.linspace(0.35, 0.65, 61):
        sc = f1_score(y, (oof >= th).astype(int))
        if sc > best_f1:
            best_t, best_f1 = float(th), float(sc)

    print(f"5-Fold OOF F1={best_f1:.5f} @ threshold={best_t:.3f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test["id"], "target": (preds >= best_t).astype(int)}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
