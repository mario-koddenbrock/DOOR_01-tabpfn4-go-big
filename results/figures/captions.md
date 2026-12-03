# Figure captions

`higgs_learning_curve.png`

**HIGGS: signal vs background.** PR-AUC on the test set (100,000 scored rows) against the number of training rows (log scale). TabPFN-3.5 (the Plus version through the Prior Labs API) on 1M rows reaches 0.870; TabPFN-4 (through the Prior Labs API) on 10M rows reaches 0.886, a difference of +0.016. The dotted line joins the two. The shaded band marks the training rows beyond TabPFN-3.5's 1M-row limit. Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.

`hot_gearbox_learning_curve.png`

**Wind farm: gearbox oil temperature.** RMSE on the test set (100,000 scored rows) against the number of training rows (log scale). TabPFN-3.5 (open weights on an NVIDIA H200) on 1M rows reaches 2.23; TabPFN-4 (through the Prior Labs API) on 9.8M rows reaches 2.21, a difference of -1.2%. The dotted line joins the two. The shaded band marks the training rows beyond TabPFN-3.5's 1M-row limit. Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.

`hot_power_learning_curve.png`

**Wind farm: power output.** RMSE on the test set (100,000 scored rows) against the number of training rows (log scale). TabPFN-3.5 (open weights on an NVIDIA H200) on 1M rows reaches 77.1; TabPFN-4 (through the Prior Labs API) on 6.9M rows reaches 76.3, a difference of -1.1%. The dotted line joins the two. The shaded band marks the training rows beyond TabPFN-3.5's 1M-row limit. Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.

`hot_stop_learning_curve.png`

**Wind farm: turbine stop within the next hour.** PR-AUC on the test set (100,000 scored rows) against the number of training rows (log scale). TabPFN-3.5 (open weights on an NVIDIA H200) on 1M rows reaches 0.024; TabPFN-4 (through the Prior Labs API) on 6.9M rows reaches 0.026, a difference of +0.002. The dotted line joins the two. The shaded band marks the training rows beyond TabPFN-3.5's 1M-row limit. Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.

`motor_tnn_learning_curve.png`

**Electric motor: magnet temperature, Kirchgässner split.** RMSE on the test set (62,404 scored rows) against the number of training rows (log scale). TabPFN-3.5 (open weights on an NVIDIA B200) on 1M rows reaches 3.44; TabPFN-4 (through the Prior Labs API) on 1.2M rows reaches 1.71, a difference of -50.3%. The dotted line joins the two. The shaded band marks the training rows beyond TabPFN-3.5's 1M-row limit. Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.

`hot_gearbox_compare.png`

**Wind farm: gearbox oil temperature.** Test-set RMSE (lower is better). Left pair: gradient boosting (grey) and TabPFN-3.5 on the same random 1M training rows. Right pair: gradient boosting and TabPFN-4 on all training rows. The y axis does not start at zero. The learning curve is `hot_gearbox_learning_curve.png`.

`hot_power_compare.png`

**Wind farm: power output.** Test-set RMSE (lower is better). Left pair: gradient boosting (grey) and TabPFN-3.5 on the same random 1M training rows. Right pair: gradient boosting and TabPFN-4 on all training rows. The y axis does not start at zero. The learning curve is `hot_power_learning_curve.png`.

`hot_stop_compare.png`

**Wind farm: turbine stop within the next hour.** Test-set PR-AUC (higher is better). Left pair: gradient boosting (grey) and TabPFN-3.5 on the same random 1M training rows. Right pair: gradient boosting and TabPFN-4 on all training rows. The y axis does not start at zero. The learning curve is `hot_stop_learning_curve.png`.
