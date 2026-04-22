import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def add_rul(df):

    max_cycle = df['cycle'].max()
    rul_map = {c: max_cycle - c for c in df['cycle'].unique()}

    df['RUL'] = df['cycle'].map(rul_map)
    return df


def normalize_features(df, scaler=None):

    features = ['voltage', 'current', 'temperature', 'capacity']

    if scaler is None:
        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])
    else:
        df[features] = scaler.transform(df[features])

    return df, scaler


