"""
=========================================================
Forest Cover Anomaly Detection using Isolation Forest
=========================================================

1. Load Forest Cover Dataset
2. Feature Selection
3. Scaling
4. Isolation Forest
5. PCA
6. Save Models
=========================================================
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading Forest Cover Dataset...")

covtype = fetch_covtype()

df = pd.DataFrame(
    covtype.data,
    columns=covtype.feature_names
)

print(
    "Dataset Shape:",
    df.shape
)

# =====================================================
# FEATURE SELECTION
# =====================================================

features = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]

# =====================================================
# SAMPLE DATA
# =====================================================

print("\nSampling Data...")

sample_df = df.sample(
    n=10000,
    random_state=42
).reset_index(drop=True)

X = sample_df[features]

print(
    "Sample Shape:",
    sample_df.shape
)

# =====================================================
# SCALING
# =====================================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)

print("Scaling Completed")

# =====================================================
# ISOLATION FOREST
# =====================================================

print("\nTraining Isolation Forest...")

iso = IsolationForest(
    contamination=0.03,
    random_state=42
)

anomaly_labels = iso.fit_predict(
    X_scaled
)

sample_df["Anomaly"] = anomaly_labels

print("Isolation Forest Completed")

# =====================================================
# ANOMALY SCORE
# =====================================================

sample_df["Anomaly_Score"] = (
    iso.decision_function(
        X_scaled
    )
)

# =====================================================
# PCA
# =====================================================

print("\nApplying PCA...")

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(
    X_scaled
)

sample_df["PCA1"] = X_pca[:, 0]
sample_df["PCA2"] = X_pca[:, 1]

print(
    "Explained Variance:",
    round(
        pca.explained_variance_ratio_.sum()*100,
        2
    ),
    "%"
)

# =====================================================
# ANOMALY SUMMARY
# =====================================================

normal_count = (
    sample_df["Anomaly"] == 1
).sum()

anomaly_count = (
    sample_df["Anomaly"] == -1
).sum()

print("\nAnomaly Summary")

print(
    "Normal Records:",
    normal_count
)

print(
    "Anomalies:",
    anomaly_count
)

# =====================================================
# FEATURE STATISTICS
# =====================================================

feature_stats = (
    sample_df
    .groupby("Anomaly")
    [features]
    .mean()
    .round(2)
)

feature_stats.to_csv(
    os.path.join(
        MODEL_DIR,
        "feature_stats.csv"
    )
)

# =====================================================
# SAVE MODELS
# =====================================================

print("\nSaving Models...")

with open(
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        scaler,
        f
    )

with open(
    os.path.join(
        MODEL_DIR,
        "isolation_forest.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        iso,
        f
    )

with open(
    os.path.join(
        MODEL_DIR,
        "pca.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        pca,
        f
    )

# =====================================================
# SAVE FEATURES
# =====================================================

with open(
    os.path.join(
        MODEL_DIR,
        "features.pkl"
    ),
    "wb"
) as f:
    pickle.dump(
        features,
        f
    )

# =====================================================
# SAVE DATASET
# =====================================================

sample_df.to_csv(
    os.path.join(
        MODEL_DIR,
        "forest_anomaly_data.csv"
    ),
    index=False
)

# =====================================================
# SAVE SUMMARY
# =====================================================

summary_df = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Normal Records",
        "Anomalies"
    ],
    "Value": [
        len(sample_df),
        normal_count,
        anomaly_count
    ]
})

summary_df.to_csv(
    os.path.join(
        MODEL_DIR,
        "summary.csv"
    ),
    index=False
)

print("Files Saved Successfully")

# =====================================================
# FINAL OUTPUT
# =====================================================

print("\nTraining Completed Successfully")
print("=" * 60)