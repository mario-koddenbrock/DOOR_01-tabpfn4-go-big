"""What the better model is worth outside the metric.

    python value.py     # reads $RESULTS_DIR/higgs/predictions, writes $RESULTS_DIR/value.json

HIGGS. A search counts events that pass a cut on the classifier score. For a small signal the expected significance
is Z = S / sqrt(B) = sqrt(L) * s * eff_S / sqrt(b * eff_B), where L is the amount of collision data (integrated
luminosity) and s, b are signal and background rates before the cut. At equal Z the data a model needs scales with
eff_B / eff_S**2, so model 4 needs (F_35 / F_4)**2 of model 3.5's data, with F = eff_S / sqrt(eff_B). Two cuts:
the best cut of each model (largest F among cuts keeping at least 100 test background events) and a fixed cut at
50% signal efficiency. Baldi et al. 2014 (the dataset's paper) use discovery significance as the physics measure of
a classifier and note that background-model uncertainties can limit it; this conversion ignores systematics.
95% intervals: 300 paired bootstrap resamples of the scored test rows.

Energy, to put the data into units people know: CERN used 1,290 GWh of electricity in 2024, an LHC operation year,
and the LHC accounts for about 55% of CERN's use during operation (CERN Environment Report 2023-2024, energy
chapter). The LHC records data for hundreds of analyses at once, so a better classifier does not switch the
machine off earlier: the saving is the collision data, and its energy is a way to price that data.

Motor. The magnet temperature cannot be measured in series motors, so control keeps a safety margin below the
magnet's limit (Kirchgässner et al. 2021). We report how much a margin of three test RMSEs shrinks, in kelvin, against
TabPFN-3.5 at its 1M-row cap and against its best training size (it gets worse with more rows on this split).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CERN_GWH_2024, LHC_SHARE = 1290, 0.55
MIN_BKG, N_BOOT = 100, 300


def _merit(y: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(-s)
    tp, fp = np.cumsum(y[o]), np.cumsum(1 - y[o])
    ok = fp >= MIN_BKG
    return float(((tp[ok] / y.sum()) / np.sqrt(fp[ok] / (1 - y).sum())).max())


def _bkg_at(y: np.ndarray, s: np.ndarray, eff_s: float = 0.5) -> float:
    return float((s[y == 0] >= np.quantile(s[y == 1], 1 - eff_s)).mean())


def _ratios(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Share of model a's collision data that model b needs for the same significance."""
    return {"best_cut": (_merit(y, a) / _merit(y, b)) ** 2, "cut_at_50pct_signal": _bkg_at(y, b) / _bkg_at(y, a)}


def higgs(results: Path) -> dict:
    pred = results / "higgs" / "predictions"
    p35 = pd.read_parquet(pred / "tabpfn35api_random_1000000.parquet").set_index("row")
    p4 = pd.read_parquet(pred / "tabpfn4_random_10000000.parquet").set_index("row")
    if not (p35.index.equals(p4.index) and (p35.y_true == p4.y_true).all()):
        raise ValueError("higgs: the two prediction files do not score the same test rows")
    y, a, b = p4.y_true.to_numpy(), p35.y_pred.to_numpy(), p4.y_pred.to_numpy()
    point = _ratios(y, a, b)
    rng = np.random.default_rng(0)
    boot = []
    for i in range(N_BOOT):
        r = rng.integers(0, len(y), len(y))
        boot.append(_ratios(y[r], a[r], b[r]))
        if (i + 1) % 100 == 0:
            print(f"higgs bootstrap {i + 1}/{N_BOOT}", flush=True)
    lhc_gwh = CERN_GWH_2024 * LHC_SHARE
    out = {}
    for k, v in point.items():
        lo, hi = np.percentile([x[k] for x in boot], [2.5, 97.5])
        out[k] = {"data_share_needed": round(v, 3), "ci95": [round(lo, 3), round(hi, 3)],
                  "data_saved": round(1 - v, 3),
                  "lhc_gwh_per_run_year_equivalent": round((1 - v) * lhc_gwh)}
    out["n_test"] = len(y)
    out["assumptions"] = {"cern_gwh_2024": CERN_GWH_2024, "lhc_share": LHC_SHARE, "min_background_events": MIN_BKG}
    return out


def motor(results: Path) -> dict:
    out = {}
    for task in ("motor_tnn",):
        rows = [json.loads(line) for line in (results / task / "results.jsonl").open()]
        r4 = max((r for r in rows if r["model"] == "tabpfn4"), key=lambda r: r["n_train"])
        m35 = "tabpfn35" if any(r["model"] == "tabpfn35" for r in rows) else "tabpfn35api"  # the curve plot.py draws
        r35 = [r for r in rows if r["model"] == m35]
        cap, best = max(r35, key=lambda r: r["n_train"]), min(r35, key=lambda r: r["rmse"])
        out[task] = {"tabpfn35_model": m35, "rmse_tabpfn4": round(r4["rmse"], 2),
                     "rmse_tabpfn35_at_cap": round(cap["rmse"], 2), "n_train_cap": cap["n_train"],
                     "rmse_tabpfn35_best": round(best["rmse"], 2), "n_train_best": best["n_train"],
                     "margin_3rmse_k": {"tabpfn4": round(3 * r4["rmse"], 1), "tabpfn35_at_cap": round(3 * cap["rmse"], 1),
                                        "tabpfn35_best": round(3 * best["rmse"], 1)},
                     "margin_gained_k_vs_cap": round(3 * (cap["rmse"] - r4["rmse"]), 1),
                     "margin_gained_k_vs_best": round(3 * (best["rmse"] - r4["rmse"]), 1)}
    return out


def main() -> None:
    results = Path(os.environ.get("RESULTS_DIR", "results"))
    value = {"higgs": higgs(results), "motor": motor(results)}
    (results / "value.json").write_text(json.dumps(value, indent=1) + "\n")
    h = value["higgs"]
    print(f"DONE: HIGGS, TabPFN-4 needs {h['cut_at_50pct_signal']['data_saved']:.0%} "
          f"(fixed cut) to {h['best_cut']['data_saved']:.0%} (best cut) less collision data; motor margin "
          f"{value['motor']['motor_tnn']['margin_gained_k_vs_best']} to {value['motor']['motor_tnn']['margin_gained_k_vs_cap']} K "
          f"smaller; -> {results / 'value.json'}", flush=True)


if __name__ == "__main__":
    main()
