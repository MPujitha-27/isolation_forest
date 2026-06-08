import streamlit as st
import pandas as pd
import pickle
import os

import plotly.express as px

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Forest Cover Anomaly Detection",
    page_icon="🌲",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

with open(
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    ),
    "rb"
) as f:
    scaler = pickle.load(f)

with open(
    os.path.join(
        MODEL_DIR,
        "isolation_forest.pkl"
    ),
    "rb"
) as f:
    iso = pickle.load(f)

with open(
    os.path.join(
        MODEL_DIR,
        "pca.pkl"
    ),
    "rb"
) as f:
    pca = pickle.load(f)

with open(
    os.path.join(
        MODEL_DIR,
        "features.pkl"
    ),
    "rb"
) as f:
    features = pickle.load(f)

df = pd.read_csv(
    os.path.join(
        MODEL_DIR,
        "forest_anomaly_data.csv"
    )
)

# =====================================================
# HEADER
# =====================================================

st.title(
    "🌲 Forest Cover Anomaly Detection"
)

st.markdown(
    """
    Detect unusual forest regions using
    **Isolation Forest** and visualize
    anomalies using **PCA**.
    """
)

# =====================================================
# KPI CARDS
# =====================================================

normal_count = (
    df["Anomaly"] == 1
).sum()

anomaly_count = (
    df["Anomaly"] == -1
).sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "🌲 Total Records",
    len(df)
)

c2.metric(
    "✅ Normal",
    normal_count
)

c3.metric(
    "🚨 Anomalies",
    anomaly_count
)

c4.metric(
    "⚠️ Anomaly %",
    round(
        anomaly_count /
        len(df) * 100,
        2
    )
)

# =====================================================
# PCA VISUALIZATION
# =====================================================

st.subheader(
    "📌 PCA Anomaly Visualization"
)

plot_df = df.copy()

plot_df["Category"] = (
    plot_df["Anomaly"]
    .map({
        1:"Normal",
        -1:"Anomaly"
    })
)

fig = px.scatter(
    plot_df,
    x="PCA1",
    y="PCA2",
    color="Category",
    hover_data=[
        "Elevation",
        "Aspect",
        "Slope"
    ],
    height=600
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# ANOMALY DISTRIBUTION
# =====================================================

st.subheader(
    "📊 Normal vs Anomaly"
)

count_df = pd.DataFrame({
    "Category":[
        "Normal",
        "Anomaly"
    ],
    "Count":[
        normal_count,
        anomaly_count
    ]
})

fig = px.bar(
    count_df,
    x="Category",
    y="Count",
    height=450
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# FEATURE ANALYSIS
# =====================================================

st.subheader(
    "📈 Feature Analysis"
)

selected_feature = st.selectbox(
    "Choose Feature",
    features
)

fig = px.box(
    df,
    x="Anomaly",
    y=selected_feature,
    color="Anomaly",
    height=450
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# RECORD EXPLORER
# =====================================================

st.subheader(
    "🔍 Forest Record Explorer"
)

row_index = st.slider(
    "Select Record",
    0,
    len(df)-1,
    0
)

st.dataframe(
    df.iloc[
        [row_index]
    ],
    use_container_width=True
)

# =====================================================
# PREDICT NEW RECORD
# =====================================================

st.subheader(
    "⚠️ Detect New Forest Anomaly"
)

col1, col2 = st.columns(2)

with col1:

    elevation = st.number_input(
        "Elevation",
        value=2500.0
    )

    aspect = st.number_input(
        "Aspect",
        value=150.0
    )

    slope = st.number_input(
        "Slope",
        value=20.0
    )

    hydro_h = st.number_input(
        "Horizontal Distance To Hydrology",
        value=200.0
    )

    hydro_v = st.number_input(
        "Vertical Distance To Hydrology",
        value=50.0
    )

with col2:

    roadway = st.number_input(
        "Distance To Roadways",
        value=1000.0
    )

    hill9 = st.number_input(
        "Hillshade 9am",
        value=220.0
    )

    hill12 = st.number_input(
        "Hillshade Noon",
        value=230.0
    )

    hill3 = st.number_input(
        "Hillshade 3pm",
        value=140.0
    )

    fire = st.number_input(
        "Distance To Fire Points",
        value=1500.0
    )

if st.button(
    "🚀 Detect Anomaly"
):

    sample = [[
        elevation,
        aspect,
        slope,
        hydro_h,
        hydro_v,
        roadway,
        hill9,
        hill12,
        hill3,
        fire
    ]]

    sample_scaled = scaler.transform(
        sample
    )

    prediction = iso.predict(
        sample_scaled
    )[0]

    score = iso.decision_function(
        sample_scaled
    )[0]

    if prediction == -1:

        st.error(
            f"🚨 Anomaly Detected | Score: {round(score,4)}"
        )

    else:

        st.success(
            f"✅ Normal Forest Region | Score: {round(score,4)}"
        )

# =====================================================
# TOP ANOMALIES
# =====================================================

st.subheader(
    "🚨 Top Anomalous Records"
)

top_anomalies = (
    df[df["Anomaly"] == -1]
    .sort_values(
        "Anomaly_Score"
    )
    .head(10)
)

st.dataframe(
    top_anomalies,
    use_container_width=True
)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    ### 🎓 AIML Project

    ✅ Isolation Forest

    ✅ Forest Cover Type Dataset

    ✅ Anomaly Detection

    ✅ PCA Visualization

    ✅ Interactive Dashboard

    ✅ Streamlit Deployment Ready
    """
)