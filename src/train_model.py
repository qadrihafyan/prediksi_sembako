"""
Training model Linear Regression untuk prediksi penjualan bulanan
toko sembako. Evaluasi menggunakan MAE, RMSE, dan R² score.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_penjualan_sembako.csv")
MODEL_DIR = os.path.join(BASE_DIR, "backend", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# 1. Load dataset
# =========================================================
df = pd.read_csv(DATA_PATH)

FEATURE_COLS = [
    "tahun", "bulan", "is_ramadan", "is_lebaran",
    "is_tahun_ajaran", "is_akhir_tahun",
    "harga_rata_rata", "jumlah_produk",
]
TARGET_COL = "total_penjualan"

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

print(f"Total data: {len(df)} bulan")
print(f"Fitur: {FEATURE_COLS}")

# =========================================================
# 2. Split train/test (80:20) — urut waktu, bukan random
#    Test set = 7 bulan terakhir (Jun-Des 2023)
# =========================================================
split_idx = int(len(df) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Train: {len(X_train)} bulan, Test: {len(X_test)} bulan")

# =========================================================
# 3. Normalisasi fitur
# =========================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 4. Training model
# =========================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# =========================================================
# 5. Evaluasi
# =========================================================
y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n=== Hasil Evaluasi Model ===")
print(f"MAE  (Mean Absolute Error) : {mae:.2f} unit")
print(f"RMSE (Root Mean Sq Error)  : {rmse:.2f} unit")
print(f"R²   (R-squared)           : {r2:.4f}")

print("\n=== Perbandingan Aktual vs Prediksi (Data Test) ===")
test_df = df.iloc[split_idx:].copy()
test_df["prediksi"] = y_pred.astype(int)
test_df["selisih"] = (test_df["prediksi"] - test_df["total_penjualan"]).abs()
print(test_df[["periode", "total_penjualan", "prediksi", "selisih"]].to_string(index=False))

print("\n=== Koefisien Fitur ===")
for feat, coef in zip(FEATURE_COLS, model.coef_):
    print(f"  {feat:<22}: {coef:+.2f}")
print(f"  {'intercept':<22}: {model.intercept_:.2f}")

# =========================================================
# 6. Simpan model, scaler, metadata
# =========================================================
with open(f"{MODEL_DIR}/lr_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(f"{MODEL_DIR}/feature_columns.pkl", "wb") as f:
    pickle.dump(FEATURE_COLS, f)

metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}
with open(f"{MODEL_DIR}/metrics.pkl", "wb") as f:
    pickle.dump(metrics, f)

print(f"\n✅ Model, scaler, feature_columns, metrics disimpan di {MODEL_DIR}/")
