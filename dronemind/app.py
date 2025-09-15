# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from drone_predictor import predict_failure_risk

DATA_FILE = Path("data/telemetry.csv")

st.set_page_config(
    page_title="DroneMind Dashboard",
    layout="wide",
    page_icon="✈️"
)

st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(135deg, #0099cc, #66ccff, #cceeff);
            color: #000000;
        }
        div[data-testid="stMetricValue"] {
            font-size: 24px;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🛰️ DroneMind - Gerçek Zamanlı Telemetri Dashboard")

@st.cache_data(ttl=1.0)
def load_data():
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)
    else:
        return pd.DataFrame(columns=["timestamp","drone_id","battery","temp","vibration","lat","lon","status"])

df = load_data()

if df.empty:
    st.warning("Henüz veri yok. Lütfen önce `run_simulator.py` çalıştır.")
    st.stop()

latest = df.sort_values("timestamp").groupby("drone_id").tail(1)


st.subheader("📋 Drone Durumları")
cols = st.columns(len(latest))
for i, (_, row) in enumerate(latest.iterrows()):
    with cols[i]:
        st.metric(label=row["drone_id"], value=f"{row['status']}")
        st.progress(int(row["battery"]))
        st.write(f"🔋 {row['battery']}%")
        st.write(f"🌡️ {row['temp']}°C")
        st.write(f"📳 {row['vibration']}")

# --- Harita ---
st.subheader("🗺️ Konum Haritası")
st.map(latest.rename(columns={"lat": "latitude", "lon": "longitude"}))

# --- Zaman Serisi ---
st.subheader("📈 Zaman Serisi Grafikleri")
metric = st.selectbox("Gösterilecek metrik", ["battery","temp","vibration"])

fig = px.line(
    df,
    x="timestamp",
    y=metric,
    color="drone_id",
    markers=False,
    title=f"{metric.capitalize()} Zaman Serisi"
)
fig.update_layout(legend_title_text='Drone')
st.plotly_chart(fig, use_container_width=True)

# --- Arıza Riski ---
st.subheader("⚠️ Arıza Riski Tahminleri")
for i, (_, row) in enumerate(latest.iterrows()):
    risk = predict_failure_risk(df[df["drone_id"] == row["drone_id"]])
    st.write(f"🚁 {row['drone_id']} - Tahmini Arıza Riski: **%{risk:.1f}**")

st.caption("🔄 Sayfa her 5 saniyede bir otomatik yenilenir.")
st.experimental_rerun()
