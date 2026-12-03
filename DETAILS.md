# Details

## Models

| Model | Where it ran | Training rows |
|---|---|---|
| TabPFN-4 | Prior Labs API, `model_path="v4_default"` | all rows, at most 10M (its limit); HIGGS: 10M of 10.5M |
| TabPFN-3.5 | open weights (`tabpfn` 10.3.0): wind farm on an NVIDIA H200, motor on an NVIDIA B200; HIGGS: Prior Labs API, `model_path="v3.5_default"` | 10k to 1M (its limit), random subsets; HIGGS 1M only |
| Gradient boosting | scikit-learn `HistGradientBoosting`, default settings, CPU | 10k to all rows |

The hosted TabPFN-3.5 is TabPFN-3.5-Plus: the open checkpoint with Prior Labs' inference optimizations
([model selection](https://docs.priorlabs.ai/models/selecting-model-version)). Each API fit costs about
2.4M tokens; the price saturates at 1M rows. Every fit records the model, the hardware, the client
version and the date in `results/<task>/results.jsonl`.

## Metrics

Each fit is scored on a fixed random sample of 100,000 test rows (motor: all 62,404). Regression tasks
report RMSE, classification tasks PR-AUC (with ROC-AUC and log loss in the result files). The result files
also hold each metric per group (the Group column below) and for the worst group. That breakdown is our own
addition, not part of the datasets' protocols, and the figures leave it out. Captions: [results/figures/captions.md](results/figures/captions.md).
All fits in one table: [results/summary.md](results/summary.md).

## Data

| Application | Source | Licence | Split | Target | Group |
|---|---|---|---|---|---|
| HIGGS | [UCI 280](https://archive.ics.uci.edu/dataset/280/higgs), Baldi, Sadowski, Whiteson 2014 ([arXiv:1402.4735](https://arxiv.org/abs/1402.4735)) | CC BY 4.0 | authors' split: last 500,000 rows test, 10.5M train | signal vs background, 53% signal | number of b-tagged jets |
| Wind farm | [Hill of Towie](https://zenodo.org/records/22662930) v2.1.0, RES on behalf of TRIG; 21 Siemens SWT-2.3-VS-82 turbines | CC BY 4.0 | time: 2016–2024 train, January 2025 to April 2026 test | gearbox oil temperature; active power while running; error stop within the next hour | turbine |
| Electric motor | Kirchgässner, Wallscheid, Böcker, Paderborn University, via the [TabArena/BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) container | CC BY-SA 4.0 | test profiles 60, 62 and 74, as in the [thermal-nn](https://github.com/wkirgsn/thermal-nn) code (commit 531f227); 1,233,912 train rows, 109 features | permanent-magnet temperature | measurement profile |

Wind farm inputs come from the same 10-minute record: wind speed statistics, ambient temperature,
turbine, month and hour in every task, plus power, generator speed, pitch and nacelle temperature
(gearbox); power setpoint, nacelle direction and whether the turbine's AeroUp retrofit was finished
(power); and the operating signals with the main component temperatures (stop). The full lists are
`TASKS` in `run.py`. Nothing is redistributed here: `data.py` downloads every dataset from its
original record.

HIGGS came out of a screen: we looked for data where gradient boosting with 1,000 trees still improves
beyond 1M rows. On HIGGS its ROC-AUC rose from 0.834 at 1M to 0.849 at 10.5M rows.

## What the gains are worth

`value.py` writes [results/value.json](results/value.json).

**HIGGS.** For a small signal the expected significance after a cut on the classifier score is
Z = S/√B ∝ √L · ε_S/√ε_B, where L is the amount of collision data. At equal Z, TabPFN-4 needs
(F_3.5/F_4)² of TabPFN-3.5's data, with F = ε_S/√ε_B. At a fixed cut keeping 50% of the signal
TabPFN-4 needs 84.7% of the data (95% interval 82.0–87.9%); at each model's best cut (at least 100
background events left) 78.6% (69.2–87.7%). Intervals: 300 paired bootstrap resamples of the test
rows. The calculation ignores systematic uncertainties of the background model, which can limit real
searches (Baldi et al. 2014). Energy: CERN used 1,290 GWh in 2024 and the LHC accounts for about 55%
of it ([CERN Environment Report 2023–2024](https://environmentreports.web.cern.ch/environment-report-2023-2024/energy/),
[CERN on its electricity use](https://home.cern/environmental-awareness-managing-and-optimising-cerns-electricity-consumption/)).
The LHC serves many analyses at once, so the saving is in collision data; the energy prices that data.

**Motor.** A margin of three test RMSEs below the magnet's temperature limit: 5.1 K with TabPFN-4, against
10.3 K with TabPFN-3.5 at 1M rows and 6.5 K with TabPFN-3.5 at its best size (10k rows). As a check, the hosted
TabPFN-3.5-Plus at 1M rows has an RMSE of 3.52 K, close to the open weights' 3.44 K.

## Photos

All three are in the public domain, from Wikimedia Commons, cropped for `images/`.

| Image | Shows | Author |
|---|---|---|
| `images/higgs.jpg` | [The ATLAS detector at CERN, November 2005](https://commons.wikimedia.org/wiki/File:Atlas_November_2005.jpg) | Frank Hommes |
| `images/wind_farm.jpg` | [Power County wind farm, Idaho](https://commons.wikimedia.org/wiki/File:Power_County_Wind_Farm_002.jpg), a stand-in: no public-domain photo of Hill of Towie was available | U.S. Department of Energy |
| `images/motor.jpg` | [Mitsubishi i-MiEV permanent-magnet synchronous motor](https://commons.wikimedia.org/wiki/File:Mitsubishi_i-MiEV_high-efficiency_permanent_magnet_synchronous_motor_(2010-10-16)_03.jpg), the motor type of the Paderborn data | OSX |

## Files

| Path | Content |
|---|---|
| `data.py` | download and preparation of each dataset |
| `run.py` | tasks, models, fits, metrics; one JSON line per fit |
| `plot.py` | figures, captions and the summary table |
| `value.py` | the conversions above |
| `run_all.sh` | everything in one command |
| `results/<task>/results.jsonl` | one line per fit |

Test predictions are written to `results/<task>/predictions/` but not committed, because they contain
the datasets' target values.

## Reproduce

```bash
TABPFN_TOKEN=<Prior Labs API key> bash run_all.sh            # all tasks, TabPFN-4 and open TabPFN-3.5
bash run_all.sh tabpfn4 tabpfn35api hgb                      # TabPFN-3.5 through the API instead
bash run_all.sh tabpfn4 -- --dry-run                         # token estimates, no fits
```

Python 3.11 or later; `run_all.sh` installs the pinned packages from `requirements.txt`. The data take
about 20 GB in `./data`. The open TabPFN-3.5 weights need a GPU with 80 GB at 1M rows; everything else
runs on a CPU because the TabPFN fits happen on Prior Labs' servers. `DATA_DIR` and `RESULTS_DIR` move
data and results; the `Dockerfile` builds the same environment on a CUDA image.
