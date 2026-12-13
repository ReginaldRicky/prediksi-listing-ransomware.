# Project Prediksi Jumlah Listing Ransomware Harian

Project praktikum Machine Learning oleh **Reginald Ricky (2455301166), 3 TI D**.

## Isi paket

- `notebooks/Project_Ransomware_Final.ipynb` - notebook final yang sudah diberi penjelasan dan dapat dijalankan di Jupyter/Colab.
- `app.py` - aplikasi dashboard Streamlit.
- `src/ransomware_ml.py` - pipeline preprocessing, modelling dan evaluasi.
- `fetch_data.py` - mengunduh dataset mentah dari Hugging Face.
- `train_model.py` - menjalankan training dan membuat file hasil.
- `results/` - tabel evaluasi, cross-validation, koefisien, dan residual yang diambil dari output eksperimen pada notebook yang diunggah.
- `DEPLOYMENT.md` - langkah deploy ke Streamlit Community Cloud.
- `data/README.md` - informasi pengambilan dataset mentah.

## Mulai menjalankan

```bash
python fetch_data.py
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Dataset mentah `data.jsonl` tidak dimasukkan dalam paket ini karena unduhan langsung pada lingkungan pembuatan berkas tidak berhasil. Unduh dengan `python fetch_data.py` atau gunakan tautan resmi yang tercantum pada `data/README.md`.

## Hasil utama eksperimen

- Dataset awal: 20.627 baris; setelah cleaning: 20.520 baris.
- Dataset modelling: 952 observasi; training 761; testing 191.
- Model terpilih: Linear Regression (RMSE CV 18,0014).
- Hasil testing: MAE 12,9222; RMSE 19,0440; R² 0,0418; WAPE 50,1758%.

Hasil menunjukkan model mengungguli baseline lag_7, tetapi akurasi prediksinya masih terbatas. Jangan menyebut listing sebagai serangan terverifikasi.
