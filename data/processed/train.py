from src.data_loader import load_to_dataframe
from src.preprocess import add_rul, normalize_features
from src.sequence import create_sequences
from src.model import build_lstm
from src.evaluate import evaluate_model

import os

# 1. Load data
df_train = load_to_dataframe("../raw/B0005.mat")
df_test  = load_to_dataframe("../raw/B0006.mat")

# 2. Add RUL
df_train = add_rul(df_train)
df_test  = add_rul(df_test)

# 3. Normalize
df_train, scaler = normalize_features(df_train)
df_test, _ = normalize_features(df_test, scaler)

print(df_train.head())

X_train, y_train = create_sequences(df_train, seq_length=20)
X_test, y_test   = create_sequences(df_test, seq_length=20)

print(X_train.shape, y_train.shape)

# 5. Build model  ✅ (MISSING BEFORE)
model = build_lstm((X_train.shape[1], X_train.shape[2]))

# 6. Train model  ✅ (MISSING BEFORE)
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# 7. Evaluate model
pred = evaluate_model(model, X_test, y_test)

# 8. Save model
os.makedirs("outputs/models", exist_ok=True)
model.save("outputs/models/rul_model.h5")

print("Model saved successfully!")