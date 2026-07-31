import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
import os

# Page configuration
st.set_page_config(
    page_title="Smart Cart Customer Clustering System",
    layout="wide",
    page_icon="🛒",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .persona-card {
        background: linear-gradient(135deg, #F1F5F9 0%, #E2E8F0 100%);
        border-left: 5px solid #3B82F6;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🛒 Smart Cart Customer Clustering & Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Customer Segmentation, 3D PCA Visualizations, Persona Analytics & Targeted Marketing Recommendations</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Configuration & Data Loading
# ---------------------------------------------------------
st.sidebar.header("📁 Data Source & Settings")

data_source = st.sidebar.radio(
    "Select Dataset Source:",
    ["✨ Built-in Demo Dataset (500 Customers)", "📤 Upload Custom CSV File"]
)

@st.cache_data
def generate_demo_data(n_samples=500, random_state=42):
    np.random.seed(random_state)
    
    # Generate realistic clusters
    # Cluster 1: High Income, High Spending
    c1_n = int(n_samples * 0.25)
    c1_income = np.random.normal(82000, 10000, c1_n)
    c1_wines = np.random.normal(600, 120, c1_n)
    c1_meat = np.random.normal(450, 100, c1_n)
    c1_kids = np.random.choice([0, 1], c1_n, p=[0.8, 0.2])
    c1_age = np.random.normal(48, 8, c1_n)
    
    # Cluster 2: Budget Family Shoppers
    c2_n = int(n_samples * 0.40)
    c2_income = np.random.normal(35000, 7000, c2_n)
    c2_wines = np.random.normal(40, 25, c2_n)
    c2_meat = np.random.normal(30, 20, c2_n)
    c2_kids = np.random.choice([1, 2, 3], c2_n, p=[0.5, 0.4, 0.1])
    c2_age = np.random.normal(40, 9, c2_n)
    
    # Cluster 3: Moderate Income / Steady Buyers
    c3_n = n_samples - c1_n - c2_n
    c3_income = np.random.normal(55000, 8000, c3_n)
    c3_wines = np.random.normal(250, 70, c3_n)
    c3_meat = np.random.normal(120, 40, c3_n)
    c3_kids = np.random.choice([0, 1], c3_n, p=[0.6, 0.4])
    c3_age = np.random.normal(54, 10, c3_n)
    
    income = np.clip(np.concatenate([c1_income, c2_income, c3_income]), 15000, 120000)
    wines = np.clip(np.concatenate([c1_wines, c2_wines, c3_wines]), 0, 1200)
    meat = np.clip(np.concatenate([c1_meat, c2_meat, c3_meat]), 0, 800)
    kids = np.concatenate([c1_kids, c2_kids, c3_kids])
    age = np.clip(np.concatenate([c1_age, c2_age, c3_age]), 22, 75).astype(int)
    
    birth_year = 2026 - age
    fruits = np.random.exponential(25, n_samples)
    fish = np.random.exponential(30, n_samples)
    sweets = np.random.exponential(20, n_samples)
    gold = np.random.exponential(35, n_samples)
    
    education_opts = np.random.choice(["Graduation", "Master", "PhD", "Basic", "2n Cycle"], n_samples, p=[0.5, 0.25, 0.15, 0.05, 0.05])
    marital_opts = np.random.choice(["Married", "Together", "Single", "Divorced", "Widow"], n_samples, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    
    dates = pd.date_range(start='2022-01-01', end='2024-12-31', periods=n_samples)
    
    df = pd.DataFrame({
        "ID": range(1001, 1001 + n_samples),
        "Year_Birth": birth_year,
        "Education": education_opts,
        "Marital_Status": marital_opts,
        "Income": np.round(income, 2),
        "Kidhome": (kids > 0).astype(int),
        "Teenhome": (kids > 1).astype(int),
        "Dt_Customer": dates.strftime('%d-%m-%Y'),
        "Recency": np.random.randint(0, 100, n_samples),
        "MntWines": np.round(wines, 2),
        "MntFruits": np.round(fruits, 2),
        "MntMeatProducts": np.round(meat, 2),
        "MntFishProducts": np.round(fish, 2),
        "MntSweetProducts": np.round(sweets, 2),
        "MntGoldProds": np.round(gold, 2),
        "NumDealsPurchases": np.random.randint(1, 10, n_samples),
        "NumWebPurchases": np.random.randint(1, 12, n_samples),
        "NumStorePurchases": np.random.randint(1, 15, n_samples),
        "NumWebVisitsMonth": np.random.randint(1, 10, n_samples)
    })
    
    # Introduce ~2% missing income for realistic imputation testing
    missing_idx = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    df.loc[missing_idx, "Income"] = np.nan
    
    return df

if "Demo" in data_source:
    raw_df = generate_demo_data()
    st.sidebar.success("Loaded built-in demo dataset (500 customers)")
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Uploaded CSV: {uploaded_file.name}")
    else:
        st.info("👋 Welcome! Select 'Built-in Demo Dataset' or upload your own CSV file in the sidebar to get started.")
        st.stop()

# ---------------------------------------------------------
# Data Preprocessing & Feature Engineering Pipeline
# ---------------------------------------------------------
@st.cache_data
def preprocess_data(df):
    df_proc = df.copy()
    
    # 1. Missing Value Imputation
    if "Income" in df_proc.columns:
        median_inc = df_proc["Income"].median()
        df_proc["Income"] = df_proc["Income"].fillna(median_inc)
        
    # 2. Feature Engineering
    if "Year_Birth" in df_proc.columns:
        df_proc["Age"] = 2026 - df_proc["Year_Birth"]
        
    if "Dt_Customer" in df_proc.columns:
        df_proc["Dt_Customer"] = pd.to_datetime(df_proc["Dt_Customer"], dayfirst=True, errors="coerce")
        ref_date = df_proc["Dt_Customer"].max() if df_proc["Dt_Customer"].notnull().any() else pd.to_datetime("2026-01-01")
        df_proc["customer_tenure_days"] = (ref_date - df_proc["Dt_Customer"]).dt.days.fillna(365)
        
    spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    existing_spend_cols = [c for c in spending_cols if c in df_proc.columns]
    if existing_spend_cols:
        df_proc["Total_Spending"] = df_proc[existing_spend_cols].sum(axis=1)
        
    if "Kidhome" in df_proc.columns and "Teenhome" in df_proc.columns:
        df_proc["Total_Children"] = df_proc["Kidhome"] + df_proc["Teenhome"]
    elif "Kidhome" in df_proc.columns:
        df_proc["Total_Children"] = df_proc["Kidhome"]
        
    if "Education" in df_proc.columns:
        df_proc["Education_Category"] = df_proc["Education"].astype(str).str.strip().replace({
            "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
            "Graduation": "Graduate",
            "Master": "Postgraduate", "PhD": "Postgraduate"
        })
        
    if "Marital_Status" in df_proc.columns:
        df_proc["Living_With"] = df_proc["Marital_Status"].astype(str).str.strip().replace({
            "Married": "Partner", "Together": "Partner",
            "Single": "Alone", "Divorced": "Alone",
            "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
        })
        
    # Columns to drop for encoding/clustering
    drop_cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer", "Education"]
    cols_to_drop = [c for c in drop_cols + existing_spend_cols if c in df_proc.columns]
    
    df_cleaned = df_proc.drop(columns=cols_to_drop, errors="ignore")
    
    # Categorical One-Hot Encoding
    cat_cols = [c for c in ["Education_Category", "Living_With"] if c in df_cleaned.columns]
    df_encoded = pd.get_dummies(df_cleaned, columns=cat_cols, drop_first=True)
    
    return df_proc, df_cleaned, df_encoded

df_raw, df_cleaned, df_encoded = preprocess_data(raw_df)

# Top Key Metrics Summary Banner
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Total Customers", f"{len(df_raw):,}")
with col_m2:
    mean_spend = df_raw["Total_Spending"].mean() if "Total_Spending" in df_raw.columns else 0
    st.metric("Avg Total Spending", f"${mean_spend:,.2f}")
with col_m3:
    med_inc = df_raw["Income"].median() if "Income" in df_raw.columns else 0
    st.metric("Median Income", f"${med_inc:,.2f}")
with col_m4:
    avg_age = df_raw["Age"].mean() if "Age" in df_raw.columns else 0
    st.metric("Average Customer Age", f"{avg_age:.1f} Yrs")

st.markdown("---")

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Data Overview",
    "🎯 Optimal K Analysis",
    "📈 Interactive Clustering & PCA",
    "🔬 Cluster Personas & Strategy",
    "🔮 Predict New Customer",
    "💾 Download Results"
])

# ---------------------------------------------------------
# Tab 1: Data Overview & Correlations
# ---------------------------------------------------------
with tab1:
    st.header("Data Overview & Feature Distributions")
    
    col_t1, col_t2 = st.columns([1, 1])
    with col_t1:
        st.subheader("Raw Data Preview")
        st.dataframe(df_raw.head(8), use_container_width=True)
    with col_t2:
        st.subheader("Engineered Dataset Preview")
        st.dataframe(df_cleaned.head(8), use_container_width=True)
        
    st.subheader("Interactive Feature Correlation Heatmap")
    num_df = df_cleaned.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr().round(2)
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Numerical Features Correlation Matrix",
        aspect="auto"
    )
    fig_corr.update_layout(height=500)
    st.plotly_chart(fig_corr, use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Optimal K Finder (Elbow & Silhouette)
# ---------------------------------------------------------
with tab2:
    st.header("Scientific Determination of Optimal Clusters (k)")
    st.markdown("Use the **Elbow Method (Inertia)** and **Silhouette Score Curve** below to evaluate the optimal cluster count $k$ for your customer base.")
    
    # Standardize features for ML
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)
    
    # Compute Elbow & Silhouette Scores for k=2 to 10
    k_range = list(range(2, 11))
    inertias = []
    silhouettes = []
    
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels_k))
        
    fig_opt = go.Figure()
    fig_opt.add_trace(go.Scatter(
        x=k_range, y=inertias, name="Inertia (Elbow Method)",
        mode="lines+markers", line=dict(color="#3B82F6", width=3)
    ))
    fig_opt.add_trace(go.Scatter(
        x=k_range, y=silhouettes, name="Silhouette Score",
        mode="lines+markers", line=dict(color="#10B981", width=3), yaxis="y2"
    ))
    
    fig_opt.update_layout(
        title="Elbow Curve vs. Silhouette Score Comparison",
        xaxis=dict(title=dict(text="Number of Clusters (k)")),
        yaxis=dict(title=dict(text="Inertia (Sum of Squared Distances)", font=dict(color="#3B82F6"))),
        yaxis2=dict(title=dict(text="Silhouette Score (Higher is better)", font=dict(color="#10B981")), overlaying="y", side="right"),
        height=450,
        legend=dict(x=0.7, y=0.95)
    )
    st.plotly_chart(fig_opt, use_container_width=True)
    
    best_k_sil = k_range[np.argmax(silhouettes)]
    st.info(f"💡 **Recommendation**: Highest Silhouette Score achieved at **k = {best_k_sil}** (Score: {max(silhouettes):.3f}).")

# ---------------------------------------------------------
# Tab 3: Interactive Clustering & 2D/3D PCA
# ---------------------------------------------------------
with tab3:
    st.header("Interactive Clustering & Dimensionality Reduction (PCA)")
    
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ Model Parameters")
    algorithm = st.sidebar.selectbox("Clustering Algorithm:", ["K-Means", "Agglomerative Hierarchical", "DBSCAN"])
    
    if algorithm in ["K-Means", "Agglomerative Hierarchical"]:
        n_clusters = st.sidebar.slider("Select Number of Clusters (k):", 2, 10, value=3)
        if algorithm == "K-Means":
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        else:
            model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X_scaled)
    else:
        eps = st.sidebar.slider("DBSCAN eps:", 0.5, 5.0, value=2.0, step=0.1)
        min_samples = st.sidebar.slider("DBSCAN min_samples:", 2, 20, value=5)
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        st.sidebar.info(f"DBSCAN found {n_clusters} clusters (noise points = {(labels == -1).sum()})")
        
    # PCA to 3 components
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    pca_df = pd.DataFrame(X_pca, columns=["PCA1", "PCA2", "PCA3"])
    pca_df["Cluster"] = labels.astype(str)
    pca_df["Income"] = df_raw["Income"].values
    pca_df["Total_Spending"] = df_raw["Total_Spending"].values if "Total_Spending" in df_raw.columns else 0
    pca_df["Age"] = df_raw["Age"].values if "Age" in df_raw.columns else 0
    
    if len(set(labels)) > 1 and -1 not in labels:
        sil_curr = silhouette_score(X_scaled, labels)
        st.metric("Current Model Silhouette Score", f"{sil_curr:.3f}")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        st.subheader("🌐 3D PCA Interactive Cluster Space")
        fig_3d = px.scatter_3d(
            pca_df, x="PCA1", y="PCA2", z="PCA3",
            color="Cluster",
            hover_data=["Income", "Total_Spending", "Age"],
            color_discrete_sequence=px.colors.qualitative.Vivid,
            title="3D PCA Customer Clusters"
        )
        fig_3d.update_layout(height=550)
        st.plotly_chart(fig_3d, use_container_width=True)
        
    with col_p2:
        st.subheader("🗺️ 2D PCA Cluster Projection")
        fig_2d = px.scatter(
            pca_df, x="PCA1", y="PCA2",
            color="Cluster",
            hover_data=["Income", "Total_Spending", "Age"],
            color_discrete_sequence=px.colors.qualitative.Vivid,
            title="2D PCA Customer Clusters"
        )
        fig_2d.update_layout(height=550)
        st.plotly_chart(fig_2d, use_container_width=True)
        
    st.subheader("🔍 Feature Domain Scatter Plot")
    if "Income" in df_raw.columns and "Total_Spending" in df_raw.columns:
        fig_feat = px.scatter(
            pca_df, x="Income", y="Total_Spending",
            color="Cluster",
            hover_data=["Age"],
            color_discrete_sequence=px.colors.qualitative.Vivid,
            title="Income vs Total Spending by Cluster"
        )
        st.plotly_chart(fig_feat, use_container_width=True)

# Save labels to global dataframe
df_clustered = df_raw.copy()
df_clustered["Cluster"] = labels

# ---------------------------------------------------------
# Tab 4: Cluster Personas & Strategy
# ---------------------------------------------------------
with tab4:
    st.header("Automated Customer Personas & Strategic Recommendations")
    
    if len(set(labels)) > 0:
        cluster_means = df_clustered.groupby("Cluster").mean(numeric_only=True).round(2)
        
        st.subheader("📊 Cluster Centroid Summary")
        st.dataframe(cluster_means, use_container_width=True)
        
        st.markdown("---")
        st.subheader("🏷️ Segment Personas & Business Action Plans")
        
        # Calculate cluster specific rules to assign persona labels
        overall_avg_inc = df_clustered["Income"].mean() if "Income" in df_clustered.columns else 50000
        overall_avg_spend = df_clustered["Total_Spending"].mean() if "Total_Spending" in df_clustered.columns else 500
        
        unique_clusters = sorted(list(set(labels)))
        
        for c in unique_clusters:
            if c == -1:
                persona_name = "⚠️ Noise / Outlier Points"
                description = "Uncategorized customer data points."
                strategy = "Monitor for data quality or special individual targeting."
            else:
                c_df = df_clustered[df_clustered["Cluster"] == c]
                c_inc = c_df["Income"].mean() if "Income" in c_df.columns else 0
                c_spend = c_df["Total_Spending"].mean() if "Total_Spending" in c_df.columns else 0
                c_kids = c_df["Total_Children"].mean() if "Total_Children" in c_df.columns else 0
                c_count = len(c_df)
                c_pct = (c_count / len(df_clustered)) * 100
                
                if c_inc >= overall_avg_inc and c_spend >= overall_avg_spend:
                    persona_name = "💎 High-Spender VIPs"
                    description = f"High income (Avg ${c_inc:,.0f}) and premium spending (Avg ${c_spend:,.0f}). Represents {c_pct:.1f}% of base."
                    strategy = "📌 Strategy: Premium loyalty programs, early access to new product releases, VIP customer service, luxury product bundles."
                elif c_kids >= 0.8 and c_spend < overall_avg_spend:
                    persona_name = "🏡 Budget Family Shoppers"
                    description = f"Family households with children (Avg {c_kids:.1f} kids). Value-focused spending (Avg ${c_spend:,.0f}). Represents {c_pct:.1f}% of base."
                    strategy = "📌 Strategy: Bulk discount offers, family meal packs, reward coupons, essential staple promotions."
                elif c_inc < overall_avg_inc and c_spend < overall_avg_spend:
                    persona_name = "🌱 Price-Sensitive / Occasional Shoppers"
                    description = f"Lower income (Avg ${c_inc:,.0f}) and conservative basket size. Represents {c_pct:.1f}% of base."
                    strategy = "📌 Strategy: Clearance sales, clearance notifications, flash deals, low-cost cart additions."
                else:
                    persona_name = "🎯 Steady Moderate Shoppers"
                    description = f"Balanced income (Avg ${c_inc:,.0f}) and consistent purchasing power. Represents {c_pct:.1f}% of base."
                    strategy = "📌 Strategy: Cross-selling related categories, regular engagement newsletters, mid-tier rewards program."
                    
            st.markdown(f"""
            <div class="persona-card">
                <h4 style="margin:0; color:#1E3A8A;">Cluster {c}: {persona_name} ({len(c_df)} Customers)</h4>
                <p style="margin: 5px 0 0 0; color:#334155;"><b>Profile:</b> {description}</p>
                <p style="margin: 5px 0 0 0; color:#065F46;"><b>Action Plan:</b> {strategy}</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        st.subheader("📈 Feature Distribution Explorer across Clusters")
        num_cols = df_clustered.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [col for col in num_cols if col not in ["ID", "Cluster"]]
        
        selected_feature = st.selectbox("Select Feature to Compare:", num_cols, index=num_cols.index("Total_Spending") if "Total_Spending" in num_cols else 0)
        
        fig_box = px.box(
            df_clustered, x="Cluster", y=selected_feature,
            color="Cluster",
            points="outliers",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            title=f"Boxplot of {selected_feature} per Cluster"
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ---------------------------------------------------------
# Tab 5: Predict New Customer Segment
# ---------------------------------------------------------
with tab5:
    st.header("🔮 Real-Time New Customer Segment Predictor")
    st.markdown("Enter a prospective customer's parameters to classify their segment and retrieve immediate marketing strategies.")
    
    with st.form("predict_form"):
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            in_age = st.number_input("Customer Age", min_value=18, max_value=90, value=35)
            in_income = st.number_input("Annual Income ($)", min_value=10000, max_value=200000, value=65000, step=1000)
            in_kids = st.selectbox("Total Children at Home", [0, 1, 2, 3])
        with col_f2:
            in_wine = st.number_input("Est. Wine Spend ($)", min_value=0, max_value=2000, value=250)
            in_meat = st.number_input("Est. Meat Spend ($)", min_value=0, max_value=2000, value=150)
            in_recency = st.number_input("Days Since Last Purchase", min_value=0, max_value=100, value=25)
        with col_f3:
            in_edu = st.selectbox("Education", ["Graduate", "Postgraduate", "Undergraduate"])
            in_living = st.selectbox("Living Situation", ["Partner", "Alone"])
            
        submit_btn = st.form_submit_button("Classify Customer Segment 🚀", use_container_width=True)
        
    if submit_btn:
        # Create input dict matching encoded df structure
        total_spend = in_wine + in_meat + 50 # estimated baseline
        
        # Build user vector
        user_data = {
            "Income": in_income,
            "Recency": in_recency,
            "Age": in_age,
            "customer_tenure_days": 365,
            "Total_Spending": total_spend,
            "Total_Children": in_kids,
            "NumDealsPurchases": 2,
            "NumWebPurchases": 4,
            "NumStorePurchases": 6,
            "NumWebVisitsMonth": 4
        }
        
        # Fill categorical dummy columns
        for col in df_encoded.columns:
            if col not in user_data:
                if f"Education_Category_{in_edu}" in col:
                    user_data[col] = 1
                elif f"Living_With_{in_living}" in col:
                    user_data[col] = 1
                else:
                    user_data[col] = 0
                    
        user_df = pd.DataFrame([user_data])[df_encoded.columns]
        
        # Scale and predict
        user_scaled = scaler.transform(user_df)
        
        if algorithm == "K-Means":
            pred_cluster = model.predict(user_scaled)[0]
        else:
            # Distance based nearest centroid prediction for Agglomerative / DBSCAN
            train_pca = X_pca
            user_pca = pca.transform(user_scaled)
            dists = np.linalg.norm(train_pca - user_pca, axis=1)
            pred_cluster = labels[np.argmin(dists)]
            
        st.success(f"🎯 Assigned Cluster: **Cluster {pred_cluster}**")
        
        # Recommendation output
        if in_income >= overall_avg_inc and total_spend >= overall_avg_spend:
            st.markdown("🏆 **Persona:** 💎 **High-Spender VIP**")
            st.markdown("🎯 **Recommended Action:** Offer VIP Loyalty Program enrollment & exclusive preview invites.")
        elif in_kids >= 1:
            st.markdown("🏆 **Persona:** 🏡 **Budget Family Shopper**")
            st.markdown("🎯 **Recommended Action:** Send digital bundle coupons & family savings promotions.")
        else:
            st.markdown("🏆 **Persona:** 🎯 **Standard / Steady Shopper**")
            st.markdown("🎯 **Recommended Action:** Engage with monthly newsletter and product cross-selling recommendations.")

# ---------------------------------------------------------
# Tab 6: Download Results
# ---------------------------------------------------------
with tab6:
    st.header("💾 Download Segmented Data & Reports")
    st.markdown("Export your fully processed dataset with assigned customer cluster labels for downstream marketing integration.")
    
    csv_data = df_clustered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Clustered Customer CSV",
        data=csv_data,
        file_name="smart_cart_clustered_customers.csv",
        mime="text/csv",
        use_container_width=True
    )
    
    st.subheader("Summary Table")
    st.dataframe(df_clustered.head(15), use_container_width=True)
