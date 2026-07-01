"""
Backend FastAPI: Sistem Prediksi Penjualan Bulanan Toko Sembako
Endpoint:
  POST /api/predict       -> prediksi penjualan 1 bulan
  POST /api/predict-range -> prediksi beberapa bulan ke depan sekaligus
  GET  /api/metrics       -> info akurasi model
  GET  /api/history       -> data historis dari dataset training
"""

import os
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_penjualan_sembako.csv")

app = FastAPI(title="Prediksi Penjualan Sembako")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model sekali saat startup
with open(f"{MODEL_DIR}/lr_model.pkl", "rb") as f:
    model = pickle.load(f)
with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open(f"{MODEL_DIR}/feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)
with open(f"{MODEL_DIR}/metrics.pkl", "rb") as f:
    metrics = pickle.load(f)

# Bulan Ramadan per tahun (bisa diperluas)
RAMADAN_CALENDAR = {
    2019: 5, 2020: 4, 2021: 4, 2022: 4, 2023: 3, 2024: 3, 2025: 3, 2026: 2
}


def get_features(tahun: int, bulan: int, harga_rata_rata: float, jumlah_produk: int) -> list:
    """Hitung semua fitur otomatis dari tahun + bulan + input user."""
    bulan_ramadan = RAMADAN_CALENDAR.get(tahun, 3)
    bulan_lebaran = bulan_ramadan + 1 if bulan_ramadan < 12 else 1

    is_ramadan = 1 if bulan == bulan_ramadan else 0
    is_lebaran = 1 if bulan == bulan_lebaran else 0
    is_tahun_ajaran = 1 if bulan in [7, 8] else 0
    is_akhir_tahun = 1 if bulan == 12 else 0

    return [tahun, bulan, is_ramadan, is_lebaran,
            is_tahun_ajaran, is_akhir_tahun, harga_rata_rata, jumlah_produk]


def predict_one(tahun, bulan, harga_rata_rata, jumlah_produk):
    feats = get_features(tahun, bulan, harga_rata_rata, jumlah_produk)
    X = scaler.transform([feats])
    pred = model.predict(X)[0]
    return max(0, int(round(pred)))


NAMA_BULAN = ["", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
              "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


class PredictInput(BaseModel):
    tahun: int = Field(..., ge=2019, le=2030)
    bulan: int = Field(..., ge=1, le=12)
    harga_rata_rata: float = Field(..., ge=5.0, le=50.0, description="Harga rata-rata sembako (ribu rupiah/kg)")
    jumlah_produk: int = Field(..., ge=1, le=200, description="Jumlah jenis produk yang dijual")


class PredictRangeInput(BaseModel):
    tahun_mulai: int = Field(..., ge=2019, le=2030)
    bulan_mulai: int = Field(..., ge=1, le=12)
    jumlah_bulan: int = Field(..., ge=1, le=24)
    harga_rata_rata: float = Field(..., ge=5.0, le=50.0)
    jumlah_produk: int = Field(..., ge=1, le=200)


@app.get("/")
def root():
    return {"status": "ok", "message": "Sistem Prediksi Penjualan Sembako jalan 🚀"}


@app.post("/api/predict")
def predict(data: PredictInput):
    try:
        hasil = predict_one(data.tahun, data.bulan, data.harga_rata_rata, data.jumlah_produk)
        bulan_ramadan = RAMADAN_CALENDAR.get(data.tahun, 3)
        bulan_lebaran = bulan_ramadan + 1 if bulan_ramadan < 12 else 1
        catatan = []
        if data.bulan == bulan_ramadan:
            catatan.append("Bulan Ramadan — permintaan biasanya meningkat signifikan")
        if data.bulan == bulan_lebaran:
            catatan.append("Bulan Lebaran — permintaan masih tinggi")
        if data.bulan in [7, 8]:
            catatan.append("Tahun ajaran baru — ada peningkatan permintaan sedang")
        if data.bulan == 12:
            catatan.append("Akhir tahun — permintaan cenderung naik")

        return {
            "periode": f"{NAMA_BULAN[data.bulan]} {data.tahun}",
            "prediksi_penjualan": hasil,
            "satuan": "unit",
            "catatan": catatan,
            "model_r2": metrics["R2"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict-range")
def predict_range(data: PredictRangeInput):
    try:
        results = []
        tahun, bulan = data.tahun_mulai, data.bulan_mulai
        for _ in range(data.jumlah_bulan):
            pred = predict_one(tahun, bulan, data.harga_rata_rata, data.jumlah_produk)
            results.append({
                "periode": f"{NAMA_BULAN[bulan]} {tahun}",
                "bulan": bulan,
                "tahun": tahun,
                "prediksi_penjualan": pred,
            })
            bulan += 1
            if bulan > 12:
                bulan = 1
                tahun += 1
        return {"prediksi": results, "model_r2": metrics["R2"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/metrics")
def get_metrics():
    return {
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "keterangan": {
            "MAE": f"Rata-rata selisih prediksi vs aktual: {metrics['MAE']} unit",
            "R2": f"Model menjelaskan {round(metrics['R2']*100, 1)}% variasi data penjualan",
        }
    }


@app.get("/api/history")
def get_history():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="File dataset tidak ditemukan.")
    df = pd.read_csv(DATA_PATH)
    return df[["periode", "total_penjualan", "is_ramadan", "is_lebaran"]].to_dict(orient="records")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
