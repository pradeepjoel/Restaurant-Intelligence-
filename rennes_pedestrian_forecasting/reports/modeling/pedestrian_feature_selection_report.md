# Pedestrian feature selection report

- Input rows: 43,559
- Training rows used: 30,177
- Numeric candidate features: 11
- Pearson high-correlation pairs: 2
- Spearman high-correlation pairs: 2
- Target column: `pedestrian_count`
- Elastic Net status: elastic_net_optuna
- Elastic Net selected features: 11

Elastic Net uses a chronological internal split inside the training period. It does not use random splitting.

## Elastic Net details

| selection_method | best_alpha | best_l1_ratio | internal_validation_rows | rows | mae | rmse | mape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| elastic_net_optuna | 0.0001486785315873038 | 0.35275489566158563 | 7745 | 7745 | 48.5780344650252 | 73.78934569461764 | 36.098620356590374 |

## Top Elastic Net features

| feature_name | coefficient | selected | absolute_coefficient | selection_method |
| --- | --- | --- | --- | --- |
| pedestrian_rolling_safe_7d | 124.93339829313321 | True | 124.93339829313321 | elastic_net_optuna |
| pedestrian_rolling_safe_28d | -73.62350222043753 | True | 73.62350222043753 | elastic_net_optuna |
| pedestrian_lag_safe_14d | 64.46662320466942 | True | 64.46662320466942 | elastic_net_optuna |
| pedestrian_lag_safe_7d | 54.11447435208425 | True | 54.11447435208425 | elastic_net_optuna |
| is_weekend | -9.703262998889352 | True | 9.703262998889352 | elastic_net_optuna |
| year | 5.133629238483997 | True | 5.133629238483997 | elastic_net_optuna |
| month | -3.0788944855931892 | True | 3.0788944855931892 | elastic_net_optuna |
| hour_bucket_order | 3.004371234700127 | True | 3.004371234700127 | elastic_net_optuna |
| latitude | 2.1539269640409726 | True | 2.1539269640409726 | elastic_net_optuna |
| day_of_week | 1.3438235442435182 | True | 1.3438235442435182 | elastic_net_optuna |
| longitude | -1.041475114017361 | True | 1.041475114017361 | elastic_net_optuna |

## Top Pearson pairs

| feature_1 | feature_2 | correlation | suggested_drop_feature | reason |
| --- | --- | --- | --- | --- |
| latitude | longitude | -1.0 | longitude | Dropped second feature after equal missingness. |
| pedestrian_rolling_safe_7d | pedestrian_rolling_safe_28d | 0.969707 | pedestrian_rolling_safe_7d | Dropped feature with more missing values. |
