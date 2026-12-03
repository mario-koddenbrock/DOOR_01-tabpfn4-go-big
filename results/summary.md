| task | model | selection | n_train | rmse | rmse_tail | rmse_group_worst | pr_auc | roc_auc | pr_auc_group_worst | fit_s | predict_s | tokens_estimate | hardware |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| higgs | hgb | random | 10,000 | nan | nan | nan | 0.797 | 0.781 | 0.784 | 0.400 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 30,000 | nan | nan | nan | 0.814 | 0.797 | 0.804 | 0.400 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 100,000 | nan | nan | nan | 0.823 | 0.806 | 0.813 | 0.800 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 300,000 | nan | nan | nan | 0.826 | 0.810 | 0.817 | 1.800 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 1,000,000 | nan | nan | nan | 0.827 | 0.811 | 0.817 | 4.600 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 3,000,000 | nan | nan | nan | 0.827 | 0.811 | 0.818 | 12.800 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | hgb | random | 10,500,000 | nan | nan | nan | 0.827 | 0.811 | 0.818 | 61.800 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| higgs | tabpfn35api | random | 10,000 | nan | nan | nan | 0.829 | 0.813 | 0.820 | 1.100 | 14.000 | 32932.000 | Prior Labs API (hosted) |
| higgs | tabpfn35api | random | 30,000 | nan | nan | nan | 0.841 | 0.825 | 0.834 | 1.000 | 23.800 | 42989.000 | Prior Labs API (hosted) |
| higgs | tabpfn35api | random | 100,000 | nan | nan | nan | 0.853 | 0.838 | 0.846 | 1.200 | 59.100 | 90435.000 | Prior Labs API (hosted) |
| higgs | tabpfn35api | random | 300,000 | nan | nan | nan | 0.862 | 0.847 | 0.856 | 1.800 | 240.500 | 330971.000 | Prior Labs API (hosted) |
| higgs | tabpfn35api | random | 1,000,000 | nan | nan | nan | 0.870 | 0.857 | 0.865 | 5.700 | 1803.200 | 2397552.000 | Prior Labs API (hosted) |
| higgs | tabpfn4 | random | 10,000,000 | nan | nan | nan | 0.886 | 0.876 | 0.882 | 24.500 | 1703.000 | 2397552.000 | Prior Labs API (hosted) |
| hot_gearbox | hgb | random | 10,000 | 2.482 | 1.612 | 3.361 | nan | nan | nan | 0.400 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 30,000 | 2.435 | 1.603 | 3.426 | nan | nan | nan | 0.600 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 100,000 | 2.399 | 1.632 | 3.395 | nan | nan | nan | 0.500 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 300,000 | 2.391 | 1.605 | 3.347 | nan | nan | nan | 0.800 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 1,000,000 | 2.388 | 1.596 | 3.350 | nan | nan | nan | 1.700 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 3,000,000 | 2.381 | 1.572 | 3.374 | nan | nan | nan | 4.800 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | hgb | random | 9,822,232 | 2.377 | 1.591 | 3.357 | nan | nan | nan | 20.900 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_gearbox | tabpfn35 | random | 10,000 | 2.329 | 1.457 | 3.348 | nan | nan | nan | 2.100 | 7.000 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_gearbox | tabpfn35 | random | 30,000 | 2.281 | 1.405 | 3.357 | nan | nan | nan | 1.400 | 13.100 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_gearbox | tabpfn35 | random | 100,000 | 2.230 | 1.433 | 3.260 | nan | nan | nan | 1.300 | 48.000 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_gearbox | tabpfn35 | random | 300,000 | 2.215 | 1.387 | 3.143 | nan | nan | nan | 1.600 | 255.200 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_gearbox | tabpfn35 | random | 1,000,000 | 2.231 | 1.392 | 3.223 | nan | nan | nan | 2.800 | 2422.100 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_gearbox | tabpfn4 | random | 9,822,232 | 2.205 | 1.349 | 3.262 | nan | nan | nan | 16.400 | 1647.000 | 2371891.000 | Prior Labs API (hosted) |
| hot_power | hgb | random | 10,000 | 88.520 | 28.783 | 134.030 | nan | nan | nan | 0.400 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 30,000 | 96.471 | 31.014 | 162.629 | nan | nan | nan | 0.600 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 100,000 | 91.045 | 26.910 | 158.546 | nan | nan | nan | 0.500 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 300,000 | 88.898 | 23.879 | 152.437 | nan | nan | nan | 0.900 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 1,000,000 | 84.240 | 24.056 | 136.964 | nan | nan | nan | 2.100 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 3,000,000 | 88.408 | 23.906 | 150.070 | nan | nan | nan | 6.000 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | hgb | random | 6,939,877 | 88.105 | 24.036 | 152.415 | nan | nan | nan | 15.400 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_power | tabpfn35 | random | 10,000 | 82.480 | 13.731 | 134.062 | nan | nan | nan | 2.200 | 7.200 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_power | tabpfn35 | random | 30,000 | 79.666 | 12.446 | 132.126 | nan | nan | nan | 1.300 | 13.200 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_power | tabpfn35 | random | 100,000 | 77.622 | 12.658 | 128.215 | nan | nan | nan | 1.300 | 48.300 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_power | tabpfn35 | random | 300,000 | 77.091 | 13.486 | 128.575 | nan | nan | nan | 1.800 | 255.900 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_power | tabpfn35 | random | 1,000,000 | 77.081 | 15.705 | 128.655 | nan | nan | nan | 3.400 | 2429.800 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_power | tabpfn4 | random | 6,939,877 | 76.262 | 14.833 | 128.730 | nan | nan | nan | 12.900 | 558.000 | 2373317.000 | Prior Labs API (hosted) |
| hot_stop | hgb | random | 10,000 | nan | nan | nan | 0.014 | 0.620 | 0.007 | 0.400 | 0.100 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 30,000 | nan | nan | nan | 0.011 | 0.620 | 0.007 | 0.100 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 100,000 | nan | nan | nan | 0.014 | 0.666 | 0.008 | 0.200 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 300,000 | nan | nan | nan | 0.015 | 0.681 | 0.012 | 0.800 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 1,000,000 | nan | nan | nan | 0.020 | 0.708 | 0.012 | 1.700 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 3,000,000 | nan | nan | nan | 0.020 | 0.713 | 0.013 | 6.300 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | hgb | random | 6,937,703 | nan | nan | nan | 0.020 | 0.714 | 0.014 | 16.600 | 0.000 | nan | 16 CPUs (x86_64), no GPU |
| hot_stop | tabpfn35 | random | 10,000 | nan | nan | nan | 0.021 | 0.666 | 0.011 | 2.100 | 8.000 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_stop | tabpfn35 | random | 30,000 | nan | nan | nan | 0.022 | 0.694 | 0.012 | 1.000 | 14.100 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_stop | tabpfn35 | random | 100,000 | nan | nan | nan | 0.028 | 0.710 | 0.014 | 1.200 | 49.800 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_stop | tabpfn35 | random | 300,000 | nan | nan | nan | 0.027 | 0.714 | 0.015 | 1.600 | 260.000 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_stop | tabpfn35 | random | 1,000,000 | nan | nan | nan | 0.024 | 0.717 | 0.013 | 2.400 | 2446.400 | nan | 16 CPUs (x86_64), NVIDIA H200 |
| hot_stop | tabpfn4 | random | 6,937,703 | nan | nan | nan | 0.026 | 0.717 | 0.015 | 21.900 | 583.900 | 2381870.000 | Prior Labs API (hosted) |
| motor_tnn | hgb | random | 10,000 | 2.489 | 3.342 | 3.008 | nan | nan | nan | 0.800 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | hgb | random | 30,000 | 2.232 | 2.486 | 3.021 | nan | nan | nan | 1.000 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | hgb | random | 100,000 | 2.329 | 2.381 | 3.092 | nan | nan | nan | 1.400 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | hgb | random | 300,000 | 2.210 | 2.725 | 2.929 | nan | nan | nan | 2.900 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | hgb | random | 1,000,000 | 2.144 | 4.145 | 3.009 | nan | nan | nan | 8.200 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | hgb | random | 1,233,912 | 2.247 | 3.011 | 2.945 | nan | nan | nan | 10.900 | 0.100 | nan | 8 CPUs (x86_64), no GPU |
| motor_tnn | tabpfn35 | random | 10,000 | 2.159 | 0.988 | 3.055 | nan | nan | nan | 16.800 | 24.900 | nan | 16 CPUs (x86_64), NVIDIA B200 |
| motor_tnn | tabpfn35 | random | 30,000 | 2.375 | 1.368 | 3.340 | nan | nan | nan | 1.400 | 51.700 | nan | 16 CPUs (x86_64), NVIDIA B200 |
| motor_tnn | tabpfn35 | random | 100,000 | 2.757 | 1.432 | 3.886 | nan | nan | nan | 1.300 | 196.600 | nan | 16 CPUs (x86_64), NVIDIA B200 |
| motor_tnn | tabpfn35 | random | 300,000 | 3.125 | 1.000 | 4.213 | nan | nan | nan | 1.900 | 958.500 | nan | 16 CPUs (x86_64), NVIDIA B200 |
| motor_tnn | tabpfn35 | random | 1,000,000 | 3.439 | 0.461 | 4.515 | nan | nan | nan | 4.500 | 7798.800 | nan | 16 CPUs (x86_64), NVIDIA B200 |
| motor_tnn | tabpfn35api | random | 1,000,000 | 3.519 | 0.437 | 4.564 | nan | nan | nan | 33.600 | 1858.500 | 2349672.000 | Prior Labs API (hosted) |
| motor_tnn | tabpfn4 | random | 1,233,912 | 1.710 | 0.224 | 2.673 | nan | nan | nan | 44.200 | 101.500 | 2349672.000 | Prior Labs API (hosted) |
