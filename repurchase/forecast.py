"""Prospective customer ranking on the UCI Online Retail transaction log."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
SHA256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"
DAY = pd.Timedelta(days=1)
END = pd.Timestamp("2011-12-09")
HORIZON = 30 * DAY
LOOKBACK = 90 * DAY
CUTOFFS = [END - n * HORIZON for n in range(9, 0, -1)]
BUDGET = 20
DRAWS = 2000
SEED = 42


def load(source: Path | None) -> pd.DataFrame:
    if source is None:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = zipfile.ZipFile(io.BytesIO(response.read())).read("Online Retail.xlsx")
    else:
        data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the original Online Retail.xlsx workbook from UCI.")
    return pd.read_excel(io.BytesIO(data), engine="openpyxl", dtype={
        "InvoiceNo": str, "StockCode": str, "CustomerID": str,
    })


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    # The final date is incomplete. Keep identifiable merchandise sales only.
    keep = (
        raw.InvoiceDate.lt(END)
        & raw.CustomerID.notna()
        & raw.InvoiceNo.str.fullmatch(r"[0-9]{6}", na=False)
        & raw.StockCode.str.fullmatch(r"[0-9]{5}[A-Za-z]*", na=False)
        & raw.Quantity.gt(0)
        & raw.UnitPrice.gt(0)
    )
    sales = raw.loc[keep].drop_duplicates().copy()
    sales["gross"] = sales.Quantity * sales.UnitPrice
    return sales


def snapshot(sales: pd.DataFrame, cutoff: pd.Timestamp):
    """One row per historically active customer. All intervals are half-open."""
    dates = sales.InvoiceDate
    past = sales.loc[dates.ge(cutoff - LOOKBACK) & dates.lt(cutoff)]
    customers = past.groupby("CustomerID", sort=True)
    x = customers.agg(
        invoices=("InvoiceNo", "nunique"),
        products=("StockCode", "nunique"),
        units=("Quantity", "sum"),
        spend=("gross", "sum"),
    )
    x["recency"] = (cutoff - customers.InvoiceDate.max()) / DAY
    x["span"] = (customers.InvoiceDate.max() - customers.InvoiceDate.min()) / DAY
    x["mean_basket"] = x.spend / x.invoices
    recent = past.loc[past.InvoiceDate.ge(cutoff - HORIZON)]
    x["recent_invoices"] = recent.groupby("CustomerID").InvoiceNo.nunique().reindex(x.index, fill_value=0)
    later = sales.loc[dates.ge(cutoff) & dates.lt(cutoff + HORIZON), "CustomerID"]
    y = x.index.isin(later).astype(int)
    return x.reset_index(drop=True), y


def models():
    return {
        "logistic": make_pipeline(
            FunctionTransformer(np.log1p), StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        ),
        "boosted": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=100, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=SEED,
        ),
    }


def pool(samples):
    return pd.concat([x for x, _ in samples], ignore_index=True), np.concatenate([y for _, y in samples])


def ranking(scores):
    return np.argsort(-scores, kind="stable")


def at_budget(y, order, percent=BUDGET):
    k = len(y) * percent // 100
    if k < 1:
        raise ValueError("Budget is too small for this cohort.")
    hits = int(y[order[:k]].sum())
    return {"reviewed": k, "hits": hits, "precision": round(hits / k, 6)}


def metrics(y, scores):
    return {
        "roc_auc": round(float(roc_auc_score(y, scores)), 6),
        "average_precision": round(float(average_precision_score(y, scores)), 6),
        **at_budget(y, ranking(scores)),
    }


def frequency_ties(y, invoices):
    """Bounds if we choose any customers tied for the last queue positions."""
    k = len(y) * BUDGET // 100
    cutoff = invoices[ranking(invoices)[k - 1]]
    above, tied = invoices > cutoff, invoices == cutoff
    fixed = int(y[above].sum())
    slots = k - int(above.sum())
    yes, no = int(y[tied].sum()), int(tied.sum() - y[tied].sum())
    return {
        "invoices_at_boundary": int(cutoff),
        "tied_customers": int(tied.sum()),
        "remaining_slots": slots,
        "min_hits": fixed + max(0, slots - no),
        "max_hits": fixed + min(slots, yes),
    }


def interval(y, model, baseline):
    # Rebuild both queues on the same customer resample. The fits stay fixed.
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(DRAWS):
        sample = rng.integers(0, len(y), size=len(y))
        rows = y[sample]
        a, b = (at_budget(rows, ranking(scores[sample]))["hits"] for scores in [model, baseline])
        deltas.append((a - b) / (len(rows) * BUDGET // 100))
    return np.quantile(deltas, [0.025, 0.975]).round(6).tolist()


def cohort(y):
    return {"customers": len(y), "positives": int(y.sum()), "prevalence": round(float(y.mean()), 6)}


def benchmark(raw):
    sales = clean(raw)
    train = [snapshot(sales, t) for t in CUTOFFS[:-2]]
    valid = snapshot(sales, CUTOFFS[-2])
    x_train, y_train = pool(train)
    xv, yv = valid
    candidates = models()
    with threadpool_limits(limits=1):
        predictions = {
            name: estimator.fit(x_train, y_train).predict_proba(xv)[:, 1]
            for name, estimator in candidates.items()
        }
        validation = {name: metrics(yv, p) for name, p in predictions.items()}
        # Primary criterion is validation hits. A tie favors the simpler model.
        selected = max(validation, key=lambda name: validation[name]["hits"])
        refit_x, refit_y = pool(train + [valid])
        fitted = models()[selected].fit(refit_x, refit_y)
        xt, yt = snapshot(sales, CUTOFFS[-1])
        scores = {
            "recency": -xt.recency.to_numpy(),
            "frequency": xt.invoices.to_numpy(dtype=float),
            "model": fitted.predict_proba(xt)[:, 1],
        }
    for name, p in {"recency": -xv.recency.to_numpy(), "frequency": xv.invoices.to_numpy(dtype=float)}.items():
        validation[name] = metrics(yv, p)
    ranks = {name: ranking(p) for name, p in scores.items()}
    curve = []
    for pct in range(5, 51, 5):
        point = {"percent": pct, "reviewed": len(yt) * pct // 100}
        for name, order in ranks.items():
            point[name] = at_budget(yt, order, pct)["hits"]
        curve.append(point)
    return {
        "dataset": "UCI Online Retail, DOI 10.24432/C5BW33",
        "raw_lines": len(raw), "retained_lines": len(sales),
        "retained_invoices": int(sales.InvoiceNo.nunique()),
        "lookback_days": 90, "horizon_days": 30,
        "budget_percent": BUDGET, "train_rows": len(y_train), "refit_rows": len(refit_y),
        "train_cutoffs": [str(t.date()) for t in CUTOFFS[:-2]],
        "validation": {"cutoff": str(CUTOFFS[-2].date()), **cohort(yv), "metrics": validation},
        "selected": selected,
        "test": {
            "cutoff": str(CUTOFFS[-1].date()), "end_exclusive": str(END.date()),
            **cohort(yt), "metrics": {name: metrics(yt, p) for name, p in scores.items()},
            "frequency_ties": frequency_ties(yt, scores["frequency"]),
            "bootstrap_draws": DRAWS,
            "precision_gain_over_recency_ci95": interval(yt, scores["model"], scores["recency"]),
            "precision_gain_over_frequency_ci95": interval(yt, scores["model"], scores["frequency"]),
            "curve": curve,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, help="Use an existing UCI workbook instead of downloading it")
    parser.add_argument("--output", type=Path, help="Save aggregate JSON to this path")
    args = parser.parse_args()
    report = json.dumps(benchmark(load(args.xlsx)), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
