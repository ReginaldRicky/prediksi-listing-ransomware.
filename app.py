import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.ransomware_ml import train_project

st.set_page_config(page_title="Prediksi Listing Ransomware", page_icon="📈", layout="wide")
st.title("Prediksi Jumlah Listing Ransomware Harian")
st.caption("Praktikum Machine Learning - Data Modelling dan Evaluation | Reginald Ricky")
st.info("Aplikasi ini memprediksi jumlah listing yang tercatat pada dataset. Listing merupakan klaim kelompok ransomware dan bukan bukti insiden yang telah diverifikasi.")

@st.cache_resource(show_spinner="Menyiapkan data dan melatih model...")
def load_project():
    return train_project(data_path="data.jsonl", output_dir="results")

with st.sidebar:
    st.header("Tentang project")
    st.write("Snapshot dataset: 6 September 2026")
    st.write("Fitur: lag 1, 7, 14, 28 hari; hari dan bulan")
    st.write("Evaluasi: MAE, RMSE, R², WAPE")
    st.caption("Jika pengunduhan otomatis gagal, letakkan data.jsonl pada folder utama aplikasi lalu refresh.")

try:
    result = load_project()
except Exception as exc:
    st.error("Data belum berhasil dimuat atau diproses.")
    st.code(str(exc))
    uploaded = st.file_uploader("Unggah data.jsonl dari sumber dataset", type=["jsonl", "json", "txt"])
    if uploaded is not None:
        Path("data.jsonl").write_bytes(uploaded.getvalue())
        st.cache_resource.clear()
        st.rerun()
    st.stop()

raw, clean, daily, model_data = result["raw"], result["clean"], result["daily"], result["model_data"]
cv, metrics, pred = result["cv"], result["metrics"], result["predictions"]
best = result["model_name"]

c1,c2,c3,c4=st.columns(4)
c1.metric("Dataset awal", f"{len(raw):,}")
c2.metric("Setelah cleaning", f"{len(clean):,}")
c3.metric("Hari pengamatan", f"{len(daily):,}")
c4.metric("Observasi modelling", f"{len(model_data):,}")

st.subheader("Tren listing harian")
fig,ax=plt.subplots(figsize=(12,4))
ax.plot(daily["date"],daily["daily_listing_count"],lw=.8,label="Listing harian")
ax.plot(daily["date"],daily["daily_listing_count"].rolling(7).mean(),lw=1.6,label="Rata-rata bergerak 7 hari")
ax.set_xlabel("Tanggal"); ax.set_ylabel("Jumlah listing"); ax.grid(alpha=.25); ax.legend()
st.pyplot(fig, clear_figure=True)

st.subheader("Perbandingan model - TimeSeriesSplit 5 fold")
st.dataframe(cv.style.format({"Rata-rata RMSE":"{:.4f}","Standar Deviasi RMSE":"{:.4f}"}),use_container_width=True)
st.success(f"Model terpilih berdasarkan RMSE validasi terendah: {best}")

left,right=st.columns(2)
with left:
    st.subheader("Evaluasi pada data testing")
    st.dataframe(metrics.style.format({"MAE":"{:.4f}","RMSE":"{:.4f}","R2":"{:.4f}","WAPE (%)":"{:.4f}"}),use_container_width=True)
with right:
    st.subheader("Prediksi vs aktual")
    st.write("Data testing: 191 hari, 28 Februari 2026 - 6 September 2026")
    show_n=st.slider("Jumlah hari yang ditampilkan",30,len(pred),min(120,len(pred)))
    chart=pred.tail(show_n).set_index("date")[["aktual","prediksi_model"]]
    st.line_chart(chart)

st.subheader("Koefisien model")
if hasattr(result["model"],"coef_"):
    coef=pd.DataFrame({"Fitur":["lag_1","lag_7","lag_14","lag_28","day_of_week","month"],"Koefisien":result["model"].coef_})
    st.bar_chart(coef.set_index("Fitur"))
    st.dataframe(coef.style.format({"Koefisien":"{:.4f}"}),use_container_width=True)

st.subheader("Unduh hasil")
st.download_button("Unduh prediksi CSV",pred.to_csv(index=False).encode("utf-8"),"hasil_prediksi_ransomware.csv","text/csv")
st.download_button("Unduh evaluasi CSV",metrics.to_csv(index=False).encode("utf-8"),"hasil_evaluasi_model.csv","text/csv")
st.caption("Catatan evaluasi: skema one-step-ahead rolling prediction menggunakan nilai aktual hari-hari sebelumnya sebagai fitur lag. Hasil ini tidak sama dengan ramalan multi-hari tanpa pembaruan data aktual.")
