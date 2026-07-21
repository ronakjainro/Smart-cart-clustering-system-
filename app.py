import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

st.set_page_config(page_title="Smart Cart Clustering", layout="wide", page_icon="🛒")

st.title("🛒 Smart Cart Customer Clustering System")
st.markdown("Welcome to the Smart Cart Clustering System. Upload your customer dataset to explore insights, segment your users, and visualize the clusters!")

# Sidebar for file upload
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file (e.g., smartcart_customers.csv)", type=["csv"])

# Define default dataset path if running locally and the file is present
default_dataset_path = r"C:\Users\rjain.RONAKJAIN\Downloads\smartcart_customers.csv"

@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    elif os.path.exists(default_dataset_path):
        return pd.read_csv(default_dataset_path)
    else:
        return None

df = load_data(uploaded_file)

if df is None:
    st.info("Awaiting CSV file to be uploaded. Please upload a file from the sidebar.")
    st.stop()

# Data Preprocessing
@st.cache_data
def preprocess_data(df):
    df = df.copy()
    
    # Missing values
    if "Income" in df.columns:
        df["Income"] = df["Income"].fillna(df["Income"].median())
        
    # Feature engineering
    if "Year_Birth" in df.columns:
        df["Age"] = 2026 - df["Year_Birth"]
        
    if "Dt_Customer" in df.columns:
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")
        reference_date = df["Dt_Customer"].max()
        df["customer_tenure_days"] = (reference_date - df["Dt_Customer"]).dt.days
        
    if all(col in df.columns for col in ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']):
        df["Total_Spending"] = df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"] + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
        
    if "Kidhome" in df.columns and "Teenhome" in df.columns:
        df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
        
    if "Education" in df.columns:
        df["Education"] = df["Education"].astype(str).str.strip().replace({
            "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
            "Graduation": "Graduate",
            "Master": "Postgraduate", "PhD": "Postgraduate"
        })
        
    if "Marital_Status" in df.columns:
        df["Living_with"] = df["Marital_Status"].astype(str).str.strip().replace({
            "Married": "Partner", "Together": "Partner",
            "Single": "Alone", "Divorced": "Alone",
            "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
        })
        
    # Drop unnecessary features
    cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
    spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    cols_to_drop = [c for c in cols + spending_cols if c in df.columns]
    
    df_cleaned = df.drop(columns=cols_to_drop)
    
    # Encoding categorical variables
    categorical_cols = [c for c in ["Education", "Living_with"] if c in df_cleaned.columns]
    df_encoded = pd.get_dummies(df_cleaned, columns=categorical_cols)
    
    return df, df_cleaned, df_encoded

df_raw, df_cleaned, df_encoded = preprocess_data(df)

tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "📈 Clustering", "🔬 Cluster Profiling"])

with tab1:
    st.header("Data Overview")
    st.write("Raw Data Snapshot:")
    st.dataframe(df_raw.head())
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Shape of raw data:** {df_raw.shape}")
    with col2:
        st.write(f"**Shape of cleaned data:** {df_cleaned.shape}")
        
    st.write("Cleaned and Engineered Data Snapshot:")
    st.dataframe(df_cleaned.head())
    
    st.subheader("Correlation Heatmap")
    numeric_df = df_cleaned.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

with tab2:
    st.header("K-Means Clustering & PCA")
    
    # Scaling and PCA
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_encoded)
    
    pca = PCA(n_components=3)
    x_pca = pca.fit_transform(x_scaled)
    
    st.sidebar.header("2. Clustering Settings")
    n_clusters = st.sidebar.slider("Select Number of Clusters (k)", min_value=2, max_value=10, value=4)
    
    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(x_pca)
    labels = kmeans.labels_
    
    # Metrics
    score = silhouette_score(x_pca, labels)
    st.metric(label=f"Silhouette Score (for k={n_clusters})", value=round(score, 3))
    
    # Adding cluster labels to the PCA dataframe
    pca_df = pd.DataFrame(x_pca, columns=["PCA1", "PCA2", "PCA3"])
    pca_df["Cluster"] = labels
    
    st.subheader("2D PCA Visualization")
    fig2d, ax2d = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster", palette="viridis", data=pca_df, ax=ax2d)
    st.pyplot(fig2d)
    
    st.subheader("3D PCA Visualization")
    fig3d = plt.figure(figsize=(10, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')
    scatter = ax3d.scatter(pca_df["PCA1"], pca_df["PCA2"], pca_df["PCA3"], c=pca_df["Cluster"], cmap="viridis")
    ax3d.set_xlabel("PCA1")
    ax3d.set_ylabel("PCA2")
    ax3d.set_zlabel("PCA3")
    fig3d.colorbar(scatter, ax=ax3d, label="Cluster")
    st.pyplot(fig3d)

with tab3:
    st.header("Cluster Profiling")
    st.write("Understand the characteristics of each cluster based on the original data.")
    
    df_profile = df_cleaned.copy()
    df_profile["Cluster"] = labels
    
    # Let user select a feature to visualize
    feature = st.selectbox("Select a numerical feature to visualize across clusters:", df_profile.select_dtypes(include=[np.number]).columns)
    
    fig_box, ax_box = plt.subplots(figsize=(10, 6))
    sns.boxplot(x="Cluster", y=feature, data=df_profile, palette="viridis", ax=ax_box)
    st.pyplot(fig_box)
    
    st.subheader("Cluster Means")
    st.dataframe(df_profile.groupby("Cluster").mean(numeric_only=True))
