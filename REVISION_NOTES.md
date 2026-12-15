# Revision notes (round 1)

| Reviewer point | Addressed by |
|---|---|
| 1 Threshold leakage | Methods text; `paper_performance_analyses.py` uses out-of-fold `cross_val_predict` for threshold selection |
| 2 Calibration environment | `calibration_analysis.py` → `table2_calibration_pinned.csv` (all metrics in pinned environment) |
| 3 Abstract inconsistencies | manuscript edits |
| 4 SHAP scale comparability | Table 4 note; Figure 3 caption |
| 5 Raw-data checks | `paper_explanation_stability.py` → `paper_model_free_spread.csv`, `paper_model_free_deciles.csv`, `paper_model_free_missingness.csv`, `fig5_raw_data_deciles` |
| 6 Gain sign/magnitude | Methods text; `paper_cost_analysis.csv` |
| 7 Missingness / leakage | `missingness_sensitivity.py` → `missingness_by_split.csv`, `missingness_indicator_sensitivity.csv` |

All analyses were rerun in the pinned environment: Python 3.13.18, scikit-learn 1.6.1, XGBoost 3.4.1, SHAP 0.52.0 (see `environment_pinned.txt`).
