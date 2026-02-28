import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import statsmodels.api as sm

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analitik Kepuasan", layout="wide")
st.title("📊 Dashboard Analitik Kepuasan Layanan")
st.caption("Analisis Data Survei untuk Evaluasi dan Strategi Peningkatan")

# ==========================================================
# LOAD DATA
# ==========================================================
@st.cache_data
def load_data():
    return pd.read_excel("Data_Survei_Kepuasan_Layanan_Kepegawaian.xlsx")

df = load_data()

indikator = df.iloc[:, 1:6].apply(pd.to_numeric, errors="coerce")

# ==========================================================
# SIDEBAR FILTER
# ==========================================================
st.sidebar.header("⚙️ Pengaturan Analisis")
cluster_option = st.sidebar.slider("Jumlah Cluster", 2, 5, 3)
show_raw = st.sidebar.checkbox("Tampilkan Data Mentah")

if show_raw:
    st.dataframe(df)

# ==========================================================
# METRIK UTAMA
# ==========================================================
st.header("1️⃣ Ringkasan Indeks Kepuasan")

mean_scores = indikator.mean()
ikm = (mean_scores.mean() / 5) * 100

col1, col2, col3 = st.columns(3)
col1.metric("Indeks Kepuasan (%)", f"{ikm:.2f}")
col2.metric("Rata-rata Skor", f"{mean_scores.mean():.2f}")
col3.metric("Total Responden", len(df))

# ==========================================================
# DISTRIBUSI SKOR
# ==========================================================
st.header("2️⃣ Distribusi Skor Responden")

fig_dist, ax_dist = plt.subplots()
indikator.mean().plot(kind="bar", ax=ax_dist)
ax_dist.set_ylim(0,5)
ax_dist.set_ylabel("Rata-rata Skor")
ax_dist.set_title("Distribusi Rata-rata Tiap Indikator")
st.pyplot(fig_dist)

# ==========================================================
# ANALISIS PRIORITAS (IMPORTANCE SIMULASI)
# ==========================================================
st.header("3️⃣ Analisis Prioritas Perbaikan")

gap = 5 - mean_scores
prioritas = gap.sort_values(ascending=False)

fig_gap, ax_gap = plt.subplots()
prioritas.plot(kind="barh", ax=ax_gap)
ax_gap.set_title("Ranking GAP (Skor Ideal - Aktual)")
st.pyplot(fig_gap)

st.warning(f"Indikator paling prioritas: **{prioritas.index[0]}**")

# ==========================================================
# REGRESI LINEAR
# ==========================================================
st.header("4️⃣ Analisis Pengaruh terhadap Kepuasan Utama")

X = sm.add_constant(indikator.iloc[:, :-1])
y = indikator.iloc[:, -1]

model = sm.OLS(y, X, missing="drop").fit()
coef = model.params[1:]

fig_reg, ax_reg = plt.subplots()
coef.plot(kind="bar", ax=ax_reg)
ax_reg.axhline(0, linestyle="--")
ax_reg.set_title("Koefisien Pengaruh")
st.pyplot(fig_reg)

st.info(f"R² Model: {model.rsquared:.2f}")
st.success(f"Faktor paling dominan: {coef.abs().idxmax()}")

# ==========================================================
# CLUSTERING DINAMIS
# ==========================================================
st.header("5️⃣ Segmentasi Responden")

scaler = StandardScaler()
scaled = scaler.fit_transform(indikator.fillna(indikator.mean()))

kmeans = KMeans(n_clusters=cluster_option, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled)

indikator_cluster = indikator.copy()
indikator_cluster["Cluster"] = clusters

cluster_mean = indikator_cluster.groupby("Cluster").mean()

fig_box, ax_box = plt.subplots()
sns.boxplot(data=indikator_cluster, x="Cluster", y=indikator.columns[-1], ax=ax_box)
ax_box.set_title("Distribusi Kepuasan per Cluster")
st.pyplot(fig_box)

st.dataframe(cluster_mean)

# ==========================================================
# INSIGHT OTOMATIS
# ==========================================================
st.header("6️⃣ Insight Otomatis")

if ikm >= 80:
    st.success("Tingkat kepuasan sangat tinggi. Fokus pada inovasi layanan.")
elif ikm >= 65:
    st.info("Kepuasan baik, namun masih ada ruang peningkatan.")
else:
    st.error("Perlu evaluasi menyeluruh pada kualitas layanan.")

st.markdown("Dashboard selesai dibuat dengan pendekatan analitik yang lebih interaktif dan modern.")