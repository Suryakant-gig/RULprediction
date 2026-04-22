import numpy as np
import pandas as pd
from scipy.io import loadmat


def load_battery_mat(path):

    data = loadmat(path)
    key = [k for k in data.keys() if not k.startswith('__')][0]
    return data[key], key


def extract_discharge_cycles(battery_struct):

    records = []

    cycles = battery_struct[0, 0]['cycle'][0]

    for i, cycle in enumerate(cycles):
        cycle_type = cycle['type'][0]

        if cycle_type != 'discharge':
            continue

        data = cycle['data'][0, 0]

        voltage = data['Voltage_measured'][0]
        current = data['Current_measured'][0]
        temperature = data['Temperature_measured'][0]
        time = data['Time'][0]

        capacity = float(data['Capacity'][0][0])

        for t in range(len(voltage)):
            records.append({
                'cycle': i,
                'time': time[t],
                'voltage': voltage[t],
                'current': current[t],
                'temperature': temperature[t],
                'capacity': capacity
            })

    return records


def load_to_dataframe(path):

    battery, key = load_battery_mat(path)
    records = extract_discharge_cycles(battery)

    df = pd.DataFrame(records)
    return df