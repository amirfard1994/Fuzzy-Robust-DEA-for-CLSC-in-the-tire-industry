import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = os.path.join(ROOT, 'data', 'raw')

def load_real_sales():
    """Monthly real sales index of U.S. automotive parts, accessories and tire stores.
    real_t = nominal_t / CPI_t * 100 (CPI: motor vehicle parts & equipment).
    The single missing CPI value (2025-10) is linearly interpolated."""
    s = pd.read_csv(os.path.join(RAW, 'fred_MRTSSM4413USN.csv'), parse_dates=['observation_date'])
    c = pd.read_csv(os.path.join(RAW, 'fred_CUUR0000SETC.csv'), parse_dates=['observation_date'])
    df = s.merge(c, on='observation_date', how='left').set_index('observation_date')
    df['cpi_interp'] = df['CUUR0000SETC'].isna()
    df['CUUR0000SETC'] = df['CUUR0000SETC'].interpolate()
    df['real'] = df['MRTSSM4413USN'] / df['CUUR0000SETC'] * 100.0
    df['y'] = np.log(df['real'])
    return df

def load_nodes():
    return pd.read_csv(os.path.join(RAW, 'ontario_nodes.csv'))

def load_observations():
    return pd.read_csv(os.path.join(RAW, 'ontario_tire_observations.csv'))
