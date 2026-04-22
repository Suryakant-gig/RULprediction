import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json
import matplotlib.pyplot as plt
import os

def evaluate_model(model, X_test, y_test):
    pred = model.predict(X_test).flatten()

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    print("MAE:", mae)
    print("RMSE:", rmse)

    # Create folders if not exist
    os.makedirs("outputs/plots", exist_ok=True)

    # Save metrics
    metrics = {"MAE": float(mae), "RMSE": float(rmse)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f)

    # Plot
    plt.figure()
    plt.plot(y_test[:500], label="Actual")
    plt.plot(pred[:500], label="Predicted")
    plt.legend()
    plt.title("RUL Prediction")
    plt.savefig("outputs/plots/prediction.png")

    return pred