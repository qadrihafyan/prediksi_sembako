"""
Generate dataset dummy penjualan bulanan toko sembako (2021-2023).
Fitur yang dipakai sebagai input model:
- bulan (1-12)
- tahun
- is_ramadan        : 1 kalau bulan Ramadan (April/Maret tergantung tahun)
- is_lebaran        : 1 kalau bulan Lebaran (sebulan setelah Ramadan)
- is_tahun_ajaran   : 1 kalau Juli-Agustus (banyak orang masak di rumah saat ortu siapkan bekal)
- is_akhir_tahun    : 1 kalau Desember
- harga_rata_rata   : harga rata-rata sembako (beras, minyak, gula) — naik-turun kecil
- jumlah_produk     : jumlah jenis produk yang dijual bulan itu

Target:
- total_penjualan   : total unit/transaksi yang terjual bulan itu (yang mau diprediksi)
"""

import numpy as np

import pandas as pd
import os

np.random.seed(99)

# Ramadan per tahun (bulan)
RAMADAN = {2019: 5, 2020: 4, 2021: 4, 2022: 4, 2023: 3}

rows = []
for tahun in [2019, 2020, 2021, 2022, 2023]:
    bulan_ramadan = RAMADAN[tahun]
    bulan_lebaran = bulan_ramadan + 1 if bulan_ramadan < 12 else 1

    for bulan in range(1, 13):
        is_ramadan = 1 if bulan == bulan_ramadan else 0
        is_lebaran = 1 if bulan == bulan_lebaran else 0
        is_tahun_ajaran = 1 if bulan in [7, 8] else 0
        is_akhir_tahun = 1 if bulan == 12 else 0

        # Base penjualan naik tiap tahun (pertumbuhan usaha)
        base = 3600 + (tahun - 2019) * 300

        # Efek musiman
        if is_ramadan:
            base += 1800
        if is_lebaran:
            base += 1200
        if is_tahun_ajaran:
            base += 400
        if is_akhir_tahun:
            base += 600

        # Noise acak supaya gak terlalu sempurna
        noise = np.random.normal(0, 250)
        total_penjualan = max(1000, int(base + noise))

        # Harga rata-rata sembako (simulasi fluktuasi harga, satuan ribu rupiah per kg)
        harga_rata_rata = round(np.random.uniform(12.5, 16.5), 1)
        # Saat Ramadan/Lebaran harga cenderung naik
        if is_ramadan or is_lebaran:
            harga_rata_rata = round(harga_rata_rata + np.random.uniform(1.5, 3.0), 1)

        jumlah_produk = np.random.randint(35, 55)

        rows.append({
            "tahun": tahun,
            "bulan": bulan,
            "is_ramadan": is_ramadan,
            "is_lebaran": is_lebaran,
            "is_tahun_ajaran": is_tahun_ajaran,
            "is_akhir_tahun": is_akhir_tahun,
            "harga_rata_rata": harga_rata_rata,
            "jumlah_produk": jumlah_produk,
            "total_penjualan": total_penjualan,
        })

df = pd.DataFrame(rows)
df["periode"] = df.apply(lambda r: f"{int(r.tahun)}-{int(r.bulan):02d}", axis=1)
df = df[["periode", "tahun", "bulan", "is_ramadan", "is_lebaran",
         "is_tahun_ajaran", "is_akhir_tahun", "harga_rata_rata",
         "jumlah_produk", "total_penjualan"]]

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(BASE_DIR, "data", "dataset_penjualan_sembako.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)

df.to_csv(out, index=False)
print(f"Dataset tersimpan: {out}")
print(f"Total baris: {len(df)}")
print("\nContoh data:")
print(df.head())
