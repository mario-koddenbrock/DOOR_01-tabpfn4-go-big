# DOOR_01: Go Big with TabPFN-4

TabPFN-3.5 learns from at most 1 million rows in context. TabPFN-4 takes 10 million. We gave TabPFN-4 all
the data and TabPFN-3.5 its 1 million, on two applications plus one additional example, and asked what the
extra rows are worth.

| Application | Training rows | TabPFN-3.5 | TabPFN-4 | Worth |
|---|---|---|---|---|
| Particle physics: Higgs signal vs background | 1M → 10M | PR-AUC 0.870 | **0.886** | 15–21% less collision data for the same discovery significance |
| Wind farm: three monitoring tasks | 1M → 7–10M | | **about 1% better** | small |
| Additional example: electric motor magnet temperature | 1M → 1.23M | RMSE 3.44 K | **1.71 K** | better model; not mainly the extra rows |

Grey in the figures is scikit-learn's gradient boosting with default settings, as a reference.
Every number, split and source is in [DETAILS.md](DETAILS.md), and the photo credits are there too.

## 1. Particle physics: HIGGS

![The ATLAS detector at CERN during construction](images/higgs.jpg)

Eleven million simulated proton collisions, labelled as Higgs signal or background, 28 kinematic
features, with the authors' test set of 500,000 events. This is the dataset where more rows keep paying
off: TabPFN-4 on 10M rows beats TabPFN-3.5 on 1M.

![HIGGS](results/figures/higgs_learning_curve.png)

Physicists score a selection by its discovery significance, S/√B. With TabPFN-4's scores a search reaches
the same significance with **15% less collision data** at a cut that keeps half the signal (95% interval
12–18%), and with 21% less at each model's best cut. The LHC uses about 710 GWh of electricity in a run
year, so for an analysis that needs a full year of data the saving is worth roughly 110–150 GWh.

## 2. Wind farm: Hill of Towie

![Wind turbines on farmland (a stand-in photo, not Hill of Towie)](images/wind_farm.jpg)

Ten-minute SCADA from 21 turbines, 2016 to 2024 for training and 2025 onwards for testing. Three tasks, each
with the same four results: gradient boosting and TabPFN-3.5 on the same 1M rows, then gradient boosting and
TabPFN-4 on all rows. The y axes zoom in on the differences and do not start at zero.

### Gearbox oil temperature

How hot the oil should be under the current conditions; a measured temperature above it points to a
developing fault. 9.8M training rows.

![Wind farm, gearbox oil temperature](results/figures/hot_gearbox_compare.png)

### Power output

How much power the turbine should produce at the current wind; a shortfall means it underperforms. 6.9M
training rows.

![Wind farm, power output](results/figures/hot_power_compare.png)

### Error stop within the next hour

Whether the turbine stops with an error in the next hour, from one ten-minute snapshot. 6.9M training rows,
0.8% of them followed by a stop.

![Wind farm, error stop within the next hour](results/figures/hot_stop_compare.png)

Both TabPFN models beat gradient boosting in all three tasks: 7–13% lower error for gearbox and power, 22–30%
higher PR-AUC for the stops. The extra rows add about 1% for gearbox and power and 9% PR-AUC for the stops;
real sensor data with a test period one year later saturates early. Learning curves:
[gearbox](results/figures/hot_gearbox_learning_curve.png), [power](results/figures/hot_power_learning_curve.png),
[stop](results/figures/hot_stop_learning_curve.png).

## 3. Additional example: electric motor magnet temperature

![A permanent-magnet synchronous motor from an electric car](images/motor.jpg)

The temperature of a motor's permanent magnets cannot be measured in series production; it has to be
estimated from currents, voltages and coolant temperatures. Paderborn University's test-bench data:
1.23M training rows, tested on the three measurement profiles that Kirchgässner et al. hold out.

![Electric motor](results/figures/motor_tnn_learning_curve.png)

TabPFN-4 on all 1.23M rows beats TabPFN-3.5 at its 1M cap: 1.71 K against 3.44 K. The curve shows that the extra rows are not the main reason. TabPFN-3.5 gets
worse as it gets more rows and does best on 10k (2.16 K). TabPFN-4 still has 21% less error than that. A
controller that keeps three errors of safety margin below the magnet's limit gains 5.2 K of usable
temperature range compared with TabPFN-3.5 at 1M rows, and 1.3 K compared with TabPFN-3.5 on 10k rows.

## Run it

```bash
TABPFN_TOKEN=<Prior Labs API key> bash run_all.sh
```

This downloads and prepares the data into `./data`, fits all models, draws `results/figures/` and
computes `results/value.json`. Options and hardware notes: [DETAILS.md](DETAILS.md#reproduce).

## License

The code is under the [MIT License](LICENSE). The datasets and photos keep their own licences,
listed in [DETAILS.md](DETAILS.md).
