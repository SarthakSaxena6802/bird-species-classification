# Results (5-fold CV, out-of-fold)

| model                                     |   micro_auc |   macro_auc |    map |
|:------------------------------------------|------------:|------------:|-------:|
| ensemble: effb0_cv + sed_cv + baseline_rf |      0.9427 |      0.9290 | 0.5475 |
| ensemble: effb0_cv + baseline_rf          |      0.9410 |      0.9278 | 0.5556 |
| effb0_cv                                  |      0.9344 |      0.9224 | 0.5158 |
| sed_cv                                    |      0.9324 |      0.9171 | 0.4719 |
| ab_mixup_cv                               |      0.9312 |      0.9213 | 0.4544 |
| baseline_rf                               |      0.9275 |      0.9121 | 0.5102 |
| ab_focal_cv                               |      0.9083 |      0.8943 | 0.3902 |
| baseline_lr                               |      0.8812 |      0.8630 | 0.3224 |
| custom_cnn_cv                             |      0.8799 |      0.8565 | 0.3080 |
| resnet18_cv                               |      0.8617 |      0.8458 | 0.2161 |
| ab_noaug_cv                               |      0.8434 |      0.8313 | 0.2929 |
| ab_heavyclean_cv                          |      0.8271 |      0.8057 | 0.3169 |
