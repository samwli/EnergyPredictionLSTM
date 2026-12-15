# Subseasonal Energy Demand Prediction with LSTMs

Exploratory LSTM models for subseasonal (1–4 week) prediction of Great Britain electricity demand from daily climate indices (NAO and the MJO RMM1/RMM2 indices). Presented as an abstract at the AGU Fall Meeting 2022 (H22P-1050).

## Contents

- `code/energy_lstm_model.py`: data processing, LSTM training, and prediction
- `code/cal_DegreeDays.py`: heating-degree-day proxy
- `data/`: climate indices and detrended electricity demand
- `result_plots/`: weekly-average predictions for weeks 1–4 (lead times of 0–3 weeks)

The original netCDF data used for the heating-degree-day proxy is too large to include here.
