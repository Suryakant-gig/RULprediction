import numpy as np


def create_sequences(df, seq_length=20):

    features = ['voltage', 'current', 'temperature', 'capacity']

    X, y = [], []

    for cycle in df['cycle'].unique():
        cycle_data = df[df['cycle'] == cycle].sort_values('time')

        data = cycle_data[features].values
        target = cycle_data['RUL'].values

        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(target[i + seq_length])

    return np.array(X), np.array(y)