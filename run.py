"""Fit one model on growing training sets and record accuracy, runtime and hardware.

The question: what do the extra rows buy? Each run fits on nested random subsets of the same training
set (10k, 30k, 100k, ... up to all rows) and scores a fixed test set, overall and on the slices where
rare data should matter (target extremes, rare operating regimes, the worst turbine or profile).
Three regression tasks (RMSE) and one rare-event classification task (PR-AUC).

    python run.py --task motor --model hgb --sizes 10000 100000 full
    python run.py --task hot_gearbox --model tabpfn4 --sizes 100000 1000000 full --dry-run
    python run.py --task hot_gearbox --model tabpfn4 --selection recent --sizes 1000000

Models: tabpfn4 and tabpfn35api (Prior Labs API, key from $TABPFN_TOKEN; the hosted TabPFN-3.5 is
TabPFN-3.5-Plus, up to 1M rows), tabpfn35 (open TabPFN-3.5 weights on an own GPU, up to 1M rows;
used during development), hgb (scikit-learn HistGradientBoosting, the cheap reference). One JSON line per (task, model,
selection, size) goes to $RESULTS_DIR/<task>/results.jsonl, predictions to .../predictions/; a rerun
skips what is already there.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from data import data_dir

# Hill of Towie: train 2016-2024, test 2025 to April 2026 (override only for a quick run on fewer years)
TEST_START = pd.Timestamp(os.environ.get("HOT_TEST_START", "2025-01-01"))


@dataclass
class Task:
    target: str
    features: list[str]
    group: str                                   # entity for the per-group (worst-case) error
    load: Callable[[], pd.DataFrame]             # returns the table with an `is_train` column
    slices: dict[str, Callable[[pd.DataFrame], pd.Series]] = field(default_factory=dict)
    kind: str = "regression"                     # or "binary"


def _motor() -> pd.DataFrame:
    df = pd.read_parquet(data_dir() / "prepared" / "motor.parquet")
    df["is_train"] = df.pop("split").eq("train")
    return df


def _motor_tnn() -> pd.DataFrame:
    """Test profiles of Kirchgässner et al.'s thermal neural network code (github.com/wkirgsn/thermal-nn,
    commit 531f227, `test_profiles = [60, 62, 74]`); all other profiles train (1,233,912 rows)."""
    df = pd.read_parquet(data_dir() / "prepared" / "motor.parquet").drop(columns="split")
    df["is_train"] = ~df["profile_id"].isin([60, 62, 74])
    return df


def _hot() -> pd.DataFrame:
    files = sorted((data_dir() / "prepared" / "hot").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no prepared Hill of Towie data; run python data.py hot")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    start = df["TimeStamp"] - pd.Timedelta(minutes=10)  # TimeStamp is the end of the interval
    df["month"], df["hour"] = start.dt.month, start.dt.hour
    aero = pd.read_csv(data_dir() / "raw" / "hill_of_towie" / "Hill_of_Towie_AeroUp_install_dates.csv")
    done = dict(zip(aero["Turbine"].str[1:].astype(int), pd.to_datetime(aero["Last date of AeroUp works"]), strict=True))
    df["aeroup"] = (df["TimeStamp"] > df["turbine"].map(done)).astype(int)  # retrofit finished on this turbine
    df["is_train"] = df["TimeStamp"] < TEST_START
    return df


def _hot_power() -> pd.DataFrame:
    df = _hot()
    return df[df["wtc_ScInOper_timeon"] >= 600].reset_index(drop=True)  # running for the whole 10 minutes


def _hot_stop() -> pd.DataFrame:
    """Rows: intervals in which the turbine ran the whole 10 minutes without error time and whose
    next hour is complete. Target: error time (wtc_ScTurSto_timeon > 0) in any of the next six
    intervals. Our own task definition; about 0.9% positive in 2023."""
    df = _hot().sort_values(["turbine", "TimeStamp"], ignore_index=True)
    g = df.groupby("turbine")
    df["stop_next_hour"] = pd.concat([g["wtc_ScTurSto_timeon"].shift(-k).gt(0) for k in range(1, 7)],
                                     axis=1).any(axis=1).astype(int)
    complete = (g["TimeStamp"].shift(-6) - df["TimeStamp"]).eq(pd.Timedelta("60min"))
    running = df["wtc_ScInOper_timeon"].ge(600) & df["wtc_ScTurSto_timeon"].eq(0)
    # the last training hour would look into the test period
    inside = df["is_train"].eq(df.groupby("turbine")["is_train"].shift(-6))
    return df[complete & running & inside].reset_index(drop=True)


def _ncmapss() -> pd.DataFrame:
    df = pd.read_parquet(data_dir() / "prepared" / "ncmapss_ds02.parquet")
    df["is_train"] = df.pop("split").eq("dev")
    df["degraded"] = 1 - df["hs"]  # hs = 1 while the engine is healthy, 0 after degradation onset
    return df


def _ncmapss_ds01_ds02() -> pd.DataFrame:
    """DS02 as above plus the DS01 development engines as extra training rows (unit + 100, so the
    unit numbers of the two subsets stay apart). The test set is unchanged: DS02's test engines."""
    extra = pd.read_parquet(data_dir() / "prepared" / "ncmapss_ds01.parquet")
    extra = extra[extra.pop("split").eq("dev")].assign(is_train=True, unit=lambda d: d["unit"] + 100)
    extra["degraded"] = 1 - extra["hs"]
    return pd.concat([extra, _ncmapss()], ignore_index=True)


# Flight conditions and the 14 measured sensors. Left out because they give the answer away: the
# cycle number (RUL = end of life - cycle), the virtual sensors and the true health parameters.
NCMAPSS_FEATURES = ["alt", "Mach", "TRA", "T2", "T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30",
                    "P40", "P50", "Nf", "Nc", "Wf", "Fc"]

def _higgs() -> pd.DataFrame:
    """The authors' split (last 500k rows test). Group = number of b-tagged jets (0-4)."""
    df = pd.read_parquet(data_dir() / "prepared" / "higgs.parquet")
    df["is_train"] = df.pop("split").eq("train")
    df["n_btag"] = (df[[f"jet{j}_btag" for j in range(1, 5)]] > 0).sum(axis=1)
    return df


TASKS: dict[str, Task] = {
    # Permanent-magnet temperature of a PMSM from currents, voltages, speed and coolant temperature:
    # the rotor temperature cannot be measured in a production motor, so it is estimated.
    "motor": Task(
        target="permanent_magnet_temperature",
        features=[],  # all columns except target, profile_id, is_train (filled in load_task)
        group="profile_id",
        load=_motor,
    ),
    # The same task on the authors' split: more training rows (1.23M) than TabPFN-3.5's 1M limit.
    "motor_tnn": Task(
        target="permanent_magnet_temperature",
        features=[],
        group="profile_id",
        load=_motor_tnn,
    ),
    # Normal-behaviour model of the gearbox oil temperature: expected temperature from the operating
    # conditions; a growing gap between expectation and measurement flags a developing fault.
    "hot_gearbox": Task(
        target="wtc_GeOilTmp_mean",
        features=["turbine", "month", "hour", "wtc_AcWindSp_mean", "wtc_AcWindSp_stddev", "wtc_ActPower_mean",
                  "wtc_GenRpm_mean", "wtc_PitcPosA_mean", "wtc_AmbieTmp_mean", "wtc_NacelTmp_mean"],
        group="turbine",
        load=_hot,
        slices={"frost": lambda d: d["wtc_AmbieTmp_mean"] < 0,
                "full_load": lambda d: d["wtc_ActPower_mean"] > 2000},
    ),
    # Expected power (power curve) from wind and weather while the turbine runs: lost-energy and
    # underperformance accounting. The power setpoint is an input: 5-20% of running intervals are
    # curtailed (setpoint < 2300 kW), where power at high wind averages ~800 instead of ~2280 kW.
    "hot_power": Task(
        target="wtc_ActPower_mean",
        features=["turbine", "month", "hour", "aeroup", "wtc_AcWindSp_mean", "wtc_AcWindSp_stddev",
                  "wtc_AcWindSp_min", "wtc_AcWindSp_max", "wtc_AmbieTmp_mean", "wtc_NacelPos_mean",
                  "wtc_PowerRef_endvalue"],
        group="turbine",
        load=_hot_power,
        slices={"high_wind": lambda d: d["wtc_AcWindSp_mean"] > 12,
                "frost": lambda d: d["wtc_AmbieTmp_mean"] < 0},
    ),
    # Will the turbine stop with an error within the next hour? Rare-event classification from the
    # current 10-minute state (operation and maintenance planning).
    "hot_stop": Task(
        target="stop_next_hour",
        features=["turbine", "month", "hour", "aeroup", "wtc_AcWindSp_mean", "wtc_AcWindSp_stddev",
                  "wtc_AcWindSp_max", "wtc_ActPower_mean", "wtc_ReactPwr_mean", "wtc_GenRpm_mean",
                  "wtc_PitcPosA_mean", "wtc_PowerRef_endvalue", "wtc_AmbieTmp_mean", "wtc_NacelTmp_mean",
                  "wtc_GeOilTmp_mean", "wtc_HSGenTmp_mean", "wtc_MainBTmp_mean"],
        group="turbine",
        load=_hot_stop,
        slices={"high_wind": lambda d: d["wtc_AcWindSp_mean"] > 12,
                "frost": lambda d: d["wtc_AmbieTmp_mean"] < 0},
        kind="binary",
    ),
    # Remaining useful life (flight cycles) of a turbofan engine from one second of flight data;
    # test engines are units never seen in training.
    "ncmapss_rul": Task(
        target="RUL",
        features=NCMAPSS_FEATURES,
        group="unit",
        load=_ncmapss,
        slices={"end_of_life": lambda d: d["RUL"] <= 10},
    ),
    # Has degradation started? Fault detection from the same second of flight data.
    "higgs": Task(
        target="signal",
        features=[],  # filled from the table: every column but target, group and is_train
        group="n_btag",
        load=_higgs,
        kind="binary",
    ),
    "ncmapss_fault": Task(
        target="degraded",
        features=NCMAPSS_FEATURES,
        group="unit",
        load=_ncmapss,
        kind="binary",
    ),    # The same two tasks with the DS01 development engines added to training (more engines, same test).
    "ncmapss12_rul": Task(
        target="RUL",
        features=NCMAPSS_FEATURES,
        group="unit",
        load=_ncmapss_ds01_ds02,
        slices={"end_of_life": lambda d: d["RUL"] <= 10},
    ),
    "ncmapss12_fault": Task(
        target="degraded",
        features=NCMAPSS_FEATURES,
        group="unit",
        load=_ncmapss_ds01_ds02,
        kind="binary",
    ),
}


def load_task(name: str) -> tuple[Task, pd.DataFrame]:
    task = TASKS[name]
    df = task.load()
    if not task.features:
        task.features = [c for c in df.columns if c not in (task.target, task.group, "is_train")]
    df = df.dropna(subset=[task.target]).reset_index(drop=True)
    return task, df


# Hosted models by name of the client's model_path ("v3.5_default" is TabPFN-3.5-Plus per
# https://docs.priorlabs.ai/models/selecting-model-version) and estimate_cost's model_version.
API_MODELS = {"tabpfn4": ("v4_default", "v4"), "tabpfn35api": ("v3.5_default", "v3.5")}


def make_model(name: str, seed: int, kind: str):
    clf = kind == "binary"
    if name in API_MODELS:
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor
        path = API_MODELS[name][0]
        return (TabPFNClassifier if clf else TabPFNRegressor)(model_path=path, random_state=seed)
    if name == "tabpfn35":
        import torch
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return (TabPFNClassifier if clf else TabPFNRegressor)(device=device, random_state=seed)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        return (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(random_state=seed)
    raise ValueError(f"unknown model {name!r}")


MAX_ROWS = {"tabpfn4": 10_000_000, "tabpfn35api": 1_000_000, "tabpfn35": 1_000_000, "hgb": None}  # documented limits


def cpus() -> float:
    """CPUs this process may use: the container's cgroup limit when there is one, else the machine's."""
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.exists():
        quota, period = limit.read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    return float(os.cpu_count())


def hardware(model: str) -> str:
    if model in API_MODELS:
        return "Prior Labs API (hosted)"
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return f"{cpus():g} CPUs ({platform.processor() or platform.machine()}), {gpu}"


def scores(task: Task, test: pd.DataFrame, y: np.ndarray, pred: np.ndarray, tail_cut: float) -> dict:
    """Regression: RMSE overall, on the top 5% of targets, per slice and per group. Binary (`pred` is
    the positive-class probability): PR-AUC overall, per slice and per group, plus ROC-AUC and log loss."""
    if task.kind == "binary":
        return _binary_scores(task, test, y, pred)

    def rmse(mask) -> float | None:
        mask = np.asarray(mask)
        return float(np.sqrt(np.mean((y[mask] - pred[mask]) ** 2))) if mask.any() else None

    out = {"rmse": rmse(np.ones(len(y), bool)), "mae": float(np.mean(np.abs(y - pred))),
           "rmse_tail": rmse(y > tail_cut)}  # hottest / highest 5% (cut from the training target)
    for name, f in task.slices.items():
        out[f"rmse_{name}"] = rmse(f(test))
    per_group = pd.Series((y - pred) ** 2).groupby(test[task.group].to_numpy()).mean() ** 0.5
    out |= {"rmse_group_median": float(per_group.median()), "rmse_group_worst": float(per_group.max())}
    return out


def _binary_scores(task: Task, test: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    def ap(mask) -> float | None:
        mask = np.asarray(mask)
        return float(average_precision_score(y[mask], p[mask])) if y[mask].any() else None

    out = {"pr_auc": ap(np.ones(len(y), bool)), "roc_auc": float(roc_auc_score(y, p)),
           "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
           "positive_rate": float(y.mean())}
    for name, f in task.slices.items():
        out[f"pr_auc_{name}"] = ap(f(test))
    groups = test[task.group].to_numpy()
    per_group = pd.Series({g: ap(groups == g) for g in np.unique(groups)}).dropna()
    out |= {"pr_auc_group_median": float(per_group.median()), "pr_auc_group_worst": float(per_group.min())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--model", choices=list(MAX_ROWS), required=True)
    ap.add_argument("--sizes", nargs="+", default=["10000", "100000", "full"],
                    help="training rows per fit; 'full' = all training rows")
    ap.add_argument("--selection", choices=["random", "recent"], default="random",
                    help="which training rows at a given size: nested random subsets, or the most recent")
    ap.add_argument("--test-rows", type=int, default=100_000, help="fixed random test sample (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=5_000_000, help="API models: refuse fits estimated above this")
    ap.add_argument("--dry-run", action="store_true", help="API models: print token estimates, fit nothing")
    args = ap.parse_args()

    t0 = time.time()
    task, df = load_task(args.task)
    train, test = df[df.is_train], df[~df.is_train]
    if args.test_rows and len(test) > args.test_rows:
        test = test.sample(args.test_rows, random_state=args.seed)
    rng = np.random.default_rng(args.seed)
    order = (rng.permutation(len(train)) if args.selection == "random"
             else np.argsort(-train["TimeStamp"].to_numpy().astype("int64"), kind="stable"))  # newest first
    tail_cut = float(np.quantile(train[task.target], 0.95)) if task.kind == "regression" else float("nan")
    X_te, y_te = test[task.features], test[task.target].to_numpy()
    print(f"{args.task}: {len(train):,} train / {len(df) - len(train):,} test rows ({len(test):,} scored), "
          f"{len(task.features)} features, model {args.model} ({time.time() - t0:.0f}s)", flush=True)

    out_dir = Path(os.environ.get("RESULTS_DIR", "results")) / args.task
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    res_file = out_dir / "results.jsonl"
    done = {(r["model"], r["selection"], r["n_train"]) for r in map(json.loads, res_file.open())} if res_file.exists() else set()

    # sizes above the training set all mean "everything": fit that size once
    sizes = sorted({min(len(train) if s == "full" else int(s), len(train)) for s in args.sizes})
    limit = MAX_ROWS[args.model]
    for i, n in enumerate(sizes, 1):
        if limit and n > limit:
            print(f"[{i}/{len(sizes)}] n={n:,}: above {args.model}'s limit of {limit:,} rows, skipped", flush=True)
            continue
        if (args.model, args.selection, n) in done:
            print(f"[{i}/{len(sizes)}] n={n:,}: already in {res_file}", flush=True)
            continue
        sub = train.iloc[order[:n]]
        X_tr, y_tr = sub[task.features], sub[task.target].to_numpy()
        tokens = None
        if args.model in API_MODELS:
            from tabpfn_client import estimate_cost
            tokens = estimate_cost(X_tr, X_te, model_version=API_MODELS[args.model][1]).estimated_cost
            print(f"[{i}/{len(sizes)}] n={n:,}: estimated {tokens:,} tokens", flush=True)
            if args.dry_run:
                continue
            if tokens > args.max_tokens:
                raise RuntimeError(f"n={n:,}: {tokens:,} tokens > --max-tokens {args.max_tokens:,}")
        model = make_model(args.model, args.seed, task.kind)
        a = time.time()
        model.fit(X_tr, y_tr)
        b = time.time()
        # The local TabPFN-3.5 predicts in chunks so that 1M training rows fit on a 40 GB GPU; test rows
        # attend only to training rows, so chunking does not change the predictions.
        chunk = 10_000 if args.model == "tabpfn35" else len(X_te)
        parts = [X_te.iloc[i : i + chunk] for i in range(0, len(X_te), chunk)]
        pred = np.concatenate([model.predict_proba(p)[:, 1] if task.kind == "binary" else model.predict(p)
                               for p in parts]).astype(float)
        c = time.time()
        row = {"task": args.task, "model": args.model, "model_path": API_MODELS.get(args.model, (None,))[0],
               "selection": args.selection, "n_train": n,
               "n_test": len(test), "seed": args.seed, "fit_s": round(b - a, 1), "predict_s": round(c - b, 1),
               "tokens_estimate": tokens, "hardware": hardware(args.model),
               "versions": {p: version(p) for p in ("tabpfn-client", "tabpfn", "scikit-learn")},
               "finished": pd.Timestamp.now(tz="UTC").isoformat()}
        row |= scores(task, test, y_te, pred, tail_cut)
        stem = f"{args.model}_{args.selection}_{n}"
        pd.DataFrame({"row": test.index, "y_true": y_te, "y_pred": pred}).to_parquet(
            out_dir / "predictions" / f"{stem}.parquet", index=False)
        with res_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        m = "pr_auc" if task.kind == "binary" else "rmse"
        detail = f"ROC-AUC {row['roc_auc']:.3f}" if task.kind == "binary" else f"tail {row['rmse_tail']:.3f}"
        print(f"[{i}/{len(sizes)}] n={n:,}: {m} {row[m]:.4f} ({detail}, worst {task.group} "
              f"{row[m + '_group_worst']:.4f}), fit {row['fit_s']}s, predict {row['predict_s']}s "
              f"| elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"DONE: {args.task} {args.model} {args.selection}; results in {res_file}", flush=True)


if __name__ == "__main__":
    main()
