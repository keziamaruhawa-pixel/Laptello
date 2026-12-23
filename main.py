import os
import numpy as np
import streamlit as st
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor

st.set_page_config(page_title="Prediksi & Rekomendasi Harga Laptop", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_laptop.joblib")
META_PATH = os.path.join(BASE_DIR, "metadata_laptop.joblib")
REKOM_PATH = os.path.join(BASE_DIR, "data_rekomendasi.csv")
EVAL_PATH = os.path.join(BASE_DIR, "hasil_evaluasi.csv")
GRAFIK_DIR = os.path.join(BASE_DIR, "grafik")

FITUR_KATEGORIKAL = [
    "Company", "Product", "TypeName", "ScreenResolution",
    "CPU_Company", "CPU_Type", "Memory", "GPU_Company",
    "GPU_Type", "OpSys"
]
FITUR_NUMERIK = ["Inches", "CPU_Frequency (GHz)", "RAM (GB)", "Weight (kg)"]
KURS_EUR_USD = 1.08  # dataset berisi harga dalam Euro


# ----------------------------------------------------------------------------
# Dataset & model
# ----------------------------------------------------------------------------
def baca_dataset():
    kandidat = [
        os.path.join(BASE_DIR, "laptop_price.csv"),
        os.path.join(BASE_DIR, "laptop_price - dataset.csv"),
    ]
    csv_path = next((p for p in kandidat if os.path.exists(p)), None)
    if csv_path is None:
        st.error(f"File dataset CSV tidak ditemukan di folder: {BASE_DIR}")
        st.stop()

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")

    df.columns = [c.strip() for c in df.columns]

    # Otomatis ekstrak kolom jika CSV memakai format mentah Kaggle
    if "Cpu" in df.columns and "CPU_Company" not in df.columns:
        df["CPU_Company"] = df["Cpu"].astype(str).apply(lambda x: x.split()[0].strip())
        df["CPU_Frequency (GHz)"] = (
            df["Cpu"].astype(str)
            .str.extract(r"(\d+(?:\.\d+)?)\s*GHz", expand=False)
            .astype(float)
        )
        df["CPU_Type"] = (
            df["Cpu"].astype(str)
            .str.replace(r"\s*\d+(?:\.\d+)?\s*GHz$", "", regex=True)
            .apply(lambda x: " ".join(x.split()[1:]).strip())
        )
    if "Ram" in df.columns and "RAM (GB)" not in df.columns:
        df["RAM (GB)"] = df["Ram"].astype(str).str.replace("GB", "", regex=False).str.strip().astype(int)
    if "Gpu" in df.columns and "GPU_Company" not in df.columns:
        df["GPU_Company"] = df["Gpu"].astype(str).apply(lambda x: x.split()[0].strip())
        df["GPU_Type"] = df["Gpu"].astype(str).apply(lambda x: " ".join(x.split()[1:]).strip())
    if "Weight" in df.columns and "Weight (kg)" not in df.columns:
        df["Weight (kg)"] = df["Weight"].astype(str).str.replace("kg", "", regex=False).str.strip().astype(float)
    if "Price_euros" in df.columns and "Price (Euro)" not in df.columns:
        df["Price (Euro)"] = df["Price_euros"].astype(float)

    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(str).str.strip()

    return df


def buat_pipeline(regressor):
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), FITUR_NUMERIK),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FITUR_KATEGORIKAL)
    ])
    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


@st.cache_resource
def muat_model_dan_meta():
    kolom_wajib = [
        "Company", "Product", "product_by_company", "TypeName", "Inches",
        "ScreenResolution", "CPU_Company", "CPU_Type", "CPU_Frequency (GHz)",
        "RAM (GB)", "Memory", "GPU_Company", "GPU_Type", "OpSys", "Weight (kg)"
    ]
    try:
        model = joblib.load(MODEL_PATH)
        meta = joblib.load(META_PATH)
        if all(k in meta for k in kolom_wajib):
            return model, meta
    except Exception:
        pass

    df = baca_dataset()
    df = df.dropna(subset=FITUR_KATEGORIKAL + FITUR_NUMERIK + ["Price (Euro)"])
    X = df[FITUR_KATEGORIKAL + FITUR_NUMERIK]
    y = df["Price (Euro)"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    model = buat_pipeline(
        GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42)
    )
    model.fit(X_train, y_train)

    product_by_company = {
        comp: sorted(df[df["Company"] == comp]["Product"].unique().tolist())
        for comp in sorted(df["Company"].unique().tolist())
    }
    meta = {
        "Company": sorted(df["Company"].unique().tolist()),
        "Product": sorted(df["Product"].unique().tolist()),
        "product_by_company": product_by_company,
        "TypeName": sorted(df["TypeName"].unique().tolist()),
        "Inches": sorted(df["Inches"].unique().tolist()),
        "ScreenResolution": sorted(df["ScreenResolution"].unique().tolist()),
        "CPU_Company": sorted(df["CPU_Company"].unique().tolist()),
        "CPU_Type": sorted(df["CPU_Type"].unique().tolist()),
        "CPU_Frequency (GHz)": sorted(df["CPU_Frequency (GHz)"].unique().tolist()),
        "RAM (GB)": sorted(df["RAM (GB)"].unique().tolist()),
        "Memory": sorted(df["Memory"].unique().tolist()),
        "GPU_Company": sorted(df["GPU_Company"].unique().tolist()),
        "GPU_Type": sorted(df["GPU_Type"].unique().tolist()),
        "OpSys": sorted(df["OpSys"].unique().tolist()),
        "Weight (kg)": sorted(df["Weight (kg)"].unique().tolist())
    }

    try:
        joblib.dump(model, MODEL_PATH)
        joblib.dump(meta, META_PATH)
    except Exception:
        pass

    return model, meta


# ----------------------------------------------------------------------------
# Rekomendasi (logika sama dengan notebook)
# ----------------------------------------------------------------------------
def beri_skor(df, harga_wajar):
    """Hitung Skor Value, Hemat, penanda anomali, dan Skor Rekomendasi."""
    d = df.copy().reset_index(drop=True)
    d["Harga Wajar (Euro)"] = np.clip(harga_wajar, 1, None).round(2)
    d["Hemat (Euro)"] = (d["Harga Wajar (Euro)"] - d["Price (Euro)"]).round(2)
    d["Skor Value (%)"] = (d["Hemat (Euro)"] / d["Harga Wajar (Euro)"] * 100).round(2)

    # skor yang terlalu ekstrem = kemungkinan data janggal / error model -> perlu dicek manual
    batas = d["Skor Value (%)"].mean() + 2 * d["Skor Value (%)"].std()
    d["Perlu Dicek"] = d["Skor Value (%)"] > batas

    layak = ~d["Perlu Dicek"]
    d["Skor Rekomendasi"] = np.nan
    d.loc[layak, "Skor Rekomendasi"] = (
        50 * d.loc[layak, "Skor Value (%)"].rank(pct=True)
        + 50 * d.loc[layak, "Hemat (Euro)"].rank(pct=True)
    ).round(1)
    return d


@st.cache_data(show_spinner="Menghitung harga wajar tiap laptop (sekali saja)...")
def muat_rekomendasi():
    kolom_hasil = ["Harga Wajar (Euro)", "Hemat (Euro)", "Skor Value (%)", "Perlu Dicek", "Skor Rekomendasi"]
    if os.path.exists(REKOM_PATH):
        try:
            d = pd.read_csv(REKOM_PATH)
            if all(k in d.columns for k in kolom_hasil + ["Price (Euro)"]):
                return d
        except Exception:
            pass

    # File belum ada (notebook belum dijalankan) -> hitung langsung
    df = baca_dataset().dropna(subset=FITUR_KATEGORIKAL + FITUR_NUMERIK + ["Price (Euro)"]).reset_index(drop=True)
    ensemble = VotingRegressor([
        ("gb", buat_pipeline(GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42))),
        ("rf", buat_pipeline(RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))),
    ])
    harga_wajar = cross_val_predict(
        ensemble, df[FITUR_KATEGORIKAL + FITUR_NUMERIK], df["Price (Euro)"],
        cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )
    return beri_skor(df, harga_wajar)


def rupiah(euro, kurs_idr):
    return euro * KURS_EUR_USD * kurs_idr


def fmt_rp(nilai):
    return f"Rp {nilai:,.0f}".replace(",", ".")


model, meta = muat_model_dan_meta()

# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
st.title("Prediksi & Rekomendasi Harga Laptop")

with st.sidebar:
    st.header("Pengaturan")
    kurs_idr = st.number_input(
        "Kurs Rupiah per 1 USD (IDR)",
        min_value=1000.0,
        value=16200.0,
        step=100.0,
        format="%.0f"
    )
    st.caption("Harga di dataset dalam Euro. Dikonversi ke USD (x 1,08) lalu ke Rupiah memakai kurs di atas.")

tab_prediksi, tab_rekom, tab_eval = st.tabs(["Prediksi Harga", "Rekomendasi Laptop", "Evaluasi Model"])

# ---------------------------- TAB 1: PREDIKSI -------------------------------
with tab_prediksi:
    st.write("Pilih spesifikasi laptop untuk menghitung estimasi harga.")

    col1, col2 = st.columns(2)
    with col1:
        company = st.selectbox("Merek Laptop", meta["Company"])
    with col2:
        product = st.selectbox("Seri / Model Laptop", meta["product_by_company"][company])

    col3, col4 = st.columns(2)
    with col3:
        typename = st.selectbox("Tipe Laptop", meta["TypeName"])
    with col4:
        inches = st.selectbox("Ukuran Layar (Inci)", meta["Inches"])

    col5, col6 = st.columns(2)
    with col5:
        screen_res = st.selectbox("Resolusi Layar", meta["ScreenResolution"])
    with col6:
        opsys = st.selectbox("Sistem Operasi", meta["OpSys"])

    col7, col8 = st.columns(2)
    with col7:
        cpu_company = st.selectbox("Merek Prosesor", meta["CPU_Company"])
    with col8:
        cpu_type = st.selectbox("Tipe Prosesor", meta["CPU_Type"])

    col9, col10 = st.columns(2)
    with col9:
        cpu_freq = st.selectbox("Kecepatan Prosesor (GHz)", meta["CPU_Frequency (GHz)"])
    with col10:
        ram = st.selectbox("Kapasitas RAM (GB)", meta["RAM (GB)"])

    col11, col12 = st.columns(2)
    with col11:
        memory = st.selectbox("Kapasitas Penyimpanan", meta["Memory"])
    with col12:
        weight = st.selectbox("Berat Laptop (kg)", meta["Weight (kg)"])

    col13, col14 = st.columns(2)
    with col13:
        gpu_company = st.selectbox("Merek Kartu Grafis", meta["GPU_Company"])
    with col14:
        gpu_type = st.selectbox("Tipe Kartu Grafis", meta["GPU_Type"])

    if st.button("Prediksi Harga Laptop", width="stretch"):
        data = pd.DataFrame([{
            "Company": company,
            "Product": product,
            "TypeName": typename,
            "Inches": inches,
            "ScreenResolution": screen_res,
            "CPU_Company": cpu_company,
            "CPU_Type": cpu_type,
            "CPU_Frequency (GHz)": cpu_freq,
            "RAM (GB)": ram,
            "Memory": memory,
            "GPU_Company": gpu_company,
            "GPU_Type": gpu_type,
            "OpSys": opsys,
            "Weight (kg)": weight
        }])

        harga_euro = model.predict(data)[0]
        harga_dolar = harga_euro * KURS_EUR_USD
        harga_rupiah = harga_dolar * kurs_idr

        hasil1, hasil2 = st.columns(2)
        with hasil1:
            st.success(f"Estimasi Harga (USD): $ {harga_dolar:,.2f}")
        with hasil2:
            st.info(f"Estimasi Harga (IDR): Rp {harga_rupiah:,.0f}")

# ---------------------------- TAB 2: REKOMENDASI ----------------------------
with tab_rekom:
    st.write(
        "Temukan laptop dengan **harga paling worth it** untuk kebutuhanmu. "
        "Model menghitung harga wajar tiap laptop dari spesifikasinya; laptop yang harganya "
        "jauh di bawah harga wajar mendapat skor rekomendasi tinggi."
    )

    rekom = muat_rekomendasi()

    f1, f2, f3 = st.columns(3)
    with f1:
        anggaran = st.number_input("Anggaran maksimal (Rp)", min_value=1_000_000,
                                   value=15_000_000, step=500_000)
    with f2:
        min_ram = st.selectbox("RAM minimal (GB)", [0] + [int(r) for r in meta["RAM (GB)"]],
                               format_func=lambda v: "Bebas" if v == 0 else f"{v} GB")
    with f3:
        top_n = st.slider("Jumlah rekomendasi", 3, 15, 5)

    f4, f5 = st.columns(2)
    with f4:
        pilih_tipe = st.multiselect("Tipe laptop (kosong = semua)", sorted(rekom["TypeName"].unique()))
    with f5:
        pilih_merek = st.multiselect("Merek (kosong = semua)", sorted(rekom["Company"].unique()))

    hasil = rekom[~rekom["Perlu Dicek"].astype(bool)].copy()
    hasil["Harga (Rp)"] = rupiah(hasil["Price (Euro)"], kurs_idr)
    hasil["Harga Wajar (Rp)"] = rupiah(hasil["Harga Wajar (Euro)"], kurs_idr)
    hasil = hasil[hasil["Harga (Rp)"] <= anggaran]
    if min_ram:
        hasil = hasil[hasil["RAM (GB)"] >= min_ram]
    if pilih_tipe:
        hasil = hasil[hasil["TypeName"].isin(pilih_tipe)]
    if pilih_merek:
        hasil = hasil[hasil["Company"].isin(pilih_merek)]
    hasil = hasil.sort_values("Skor Rekomendasi", ascending=False).head(top_n)

    if hasil.empty:
        st.warning("Tidak ada laptop yang cocok dengan filter tersebut. Coba naikkan anggaran atau longgarkan filter.")
    else:
        terbaik = hasil.iloc[0]
        st.success(
            f"**Paling direkomendasikan:** {terbaik['Company']} {terbaik['Product']} "
            f"({terbaik['TypeName']}) | {terbaik['CPU_Type']}, RAM {int(terbaik['RAM (GB)'])} GB, "
            f"{terbaik['Memory']}, GPU {terbaik['GPU_Type']}\n\n"
            f"Harga {fmt_rp(terbaik['Harga (Rp)'])}, sedangkan harga wajar berdasarkan spesifikasinya "
            f"sekitar {fmt_rp(terbaik['Harga Wajar (Rp)'])} "
            f"(**{terbaik['Skor Value (%)']:.0f}% lebih murah**)."
        )

        tampil = pd.DataFrame({
            "Peringkat": range(1, len(hasil) + 1),
            "Merek": hasil["Company"].values,
            "Model": hasil["Product"].values,
            "Tipe": hasil["TypeName"].values,
            "Prosesor": hasil["CPU_Type"].values,
            "RAM (GB)": hasil["RAM (GB)"].astype(int).values,
            "Penyimpanan": hasil["Memory"].values,
            "GPU": hasil["GPU_Type"].values,
            "Harga": [fmt_rp(v) for v in hasil["Harga (Rp)"]],
            "Harga Wajar": [fmt_rp(v) for v in hasil["Harga Wajar (Rp)"]],
            "Lebih Murah (%)": hasil["Skor Value (%)"].round(1).values,
            "Skor Rekomendasi": hasil["Skor Rekomendasi"].values,
        })
        st.dataframe(tampil, width="stretch", hide_index=True)

    with st.expander("Cara kerja & catatan penting"):
        st.markdown(
            "- **Harga wajar** dihitung model (rata-rata Gradient Boosting + Random Forest) dengan validasi silang, "
            "sehingga tiap laptop dinilai oleh model yang tidak pernah melihat laptop itu.\n"
            "- **Skor Rekomendasi** menggabungkan seberapa murah (%) dan seberapa besar penghematan nominalnya.\n"
            "- Laptop dengan selisih harga yang terlalu ekstrem **disembunyikan** karena kemungkinan data janggal atau "
            "kesalahan model, bukan penawaran sungguhan.\n"
            "- Harga berasal dari dataset (harga Euro era 2017-2018), jadi gunakan sebagai pembanding relatif, "
            "bukan harga pasar saat ini."
        )

# ---------------------------- TAB 3: EVALUASI -------------------------------
with tab_eval:
    st.subheader("Hasil Evaluasi Model Regresi")
    if os.path.exists(EVAL_PATH):
        st.write("Perbandingan performa pada data **training** dan **testing** (hasil dari notebook).")
        st.dataframe(pd.read_csv(EVAL_PATH), width="stretch", hide_index=True)
    else:
        st.info("Tabel evaluasi belum tersedia. Jalankan seluruh sel di `prediksi_harga_laptop.ipynb` terlebih dahulu.")

    daftar_grafik = [
        ("1_evaluasi_metrik_model.png", "Perbandingan metrik model (train vs test)"),
        ("2_testing_aktual_vs_prediksi.png", "Hasil testing: harga aktual vs prediksi"),
        ("3_testing_analisis_residual.png", "Analisis error hasil testing"),
        ("4_feature_importance.png", "Fitur paling berpengaruh terhadap harga"),
        ("5_top10_rekomendasi.png", "Top 10 laptop paling direkomendasikan"),
    ]
    ada = [(os.path.join(GRAFIK_DIR, f), cap) for f, cap in daftar_grafik
           if os.path.exists(os.path.join(GRAFIK_DIR, f))]
    for path, cap in ada:
        st.image(path, caption=cap, width="stretch")
    if not ada:
        st.info("Grafik belum tersedia. Jalankan notebook untuk membuat folder `grafik/`.")
