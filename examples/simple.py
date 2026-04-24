"""
Simple Time Series Generation Example
Using the new timeseries_dataset_generator library
"""

import sys
from pathlib import Path
import numpy as np
import random
import pandas as pd

from timeseries_dataset_generator.core.generator import TimeSeriesGenerator
from timeseries_dataset_generator.generators import (
    generate_ar_dataset,
    generate_linear_trend_dataset,
    generate_point_anomaly_dataset,
    generate_collective_anomaly_dataset,
    generate_contextual_anomaly_dataset,
    generate_garch_dataset,
    generate_single_seasonality_dataset,
    generate_mean_shift_dataset,
    generate_trend_shift_dataset,
    generate_multiple_seasonality_dataset,
    generate_cubic_trend_dataset,
    generate_variance_shift_dataset,
    generate_arima_dataset
)


import matplotlib.pyplot as plt
import os

def plot_series(df, title="Time Series", shift_indices=None, filename="plot.png"):
    series = df['data'].values

    plt.figure(figsize=(10, 4))
    plt.plot(series, label='Series')

    # Mark shift points if provided
    if shift_indices is not None:
        for idx in shift_indices:
            plt.axvline(x=idx, linestyle='--')

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save in current working directory
    save_path = os.path.join(os.getcwd(), filename)
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Plot saved to: {save_path}")


ts = TimeSeriesGenerator()
#df,info = ts.generate_stationary_base_series()

#plot_series(df, title="Base Stationary Series", filename="base_stationary_series.png")

df_seas,info_seas = ts.generate_seasonality_from_base_series(kind='sarma')
plot_series(df_seas, title="SARMA Seasonality Series", filename="sarma_seasonality_series.png")

#df_trend, info_trend = ts.generate_deterministic_trend_linear(df_seas, sign = None, slope= 0.05, 
#noise_std = None, intercept = 1, scale_factor = 1)
#plot_series(df_trend, title="Linear Trend Series", filename="linear_trend_series.png")

df_shift, info_shift = ts.generate_mean_shift(
    df_seas, num_breaks=1 ,signs=[1], location= 'middle',  seasonal_period= info_seas['period'])
    #slope= info_trend['slope'], intercept= info_trend['intercept'], scale_factor=1
    
plot_series(df_shift, title="Mean Shift Series", shift_indices=info_shift['shift_indices'], filename="mean_shift_series.png")

print(info_seas)
