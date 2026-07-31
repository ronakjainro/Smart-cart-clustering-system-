# 🛒 Smart Cart Customer Clustering & Intelligence System

An interactive, production-ready Machine Learning web application built with **Streamlit**, **Scikit-Learn**, **Plotly**, and **Pandas** for retail and e-commerce customer segmentation using **K-Means**, **Hierarchical Clustering**, **DBSCAN**, and **Principal Component Analysis (PCA)**.

---

## 🌟 Key Features

- **✨ Built-in Demo Dataset & Custom CSV Support**:
  - Instant out-of-the-box demo generator (500 customers) for immediate web testing.
  - Custom CSV upload support with flexible schema handling.

- **📊 Data Overview & Feature Analysis**:
  - Missing value imputation and automatic feature engineering (`Age`, `Total_Spending`, `Total_Children`, `Tenure`).
  - Interactive Plotly correlation matrix and metric overview cards.

- **🎯 Scientific Optimal $K$ Finder**:
  - Dual-axis graph combining the **Elbow Method (Inertia)** and **Silhouette Score Curve** across $k \in [2, 10]$ to scientifically pick the best cluster count.

- **🌐 Interactive 3D & 2D PCA Clustering**:
  - Support for **K-Means**, **Agglomerative Hierarchical Clustering**, and **DBSCAN**.
  - Interactive 3D & 2D PCA scatter plots powered by **Plotly** with rich hover tooltips.
  - Real-time Silhouette score evaluation.

- **🔬 Automated Customer Personas & Marketing Action Plans**:
  - Intelligent cluster labeling based on centroid profiles (e.g. *💎 High-Spender VIPs*, *🏡 Budget Family Shoppers*, *🌱 Price-Sensitive Shoppers*, *🎯 Steady Moderate Shoppers*).
  - Business strategy and targeted marketing recommendations tailored to each segment.
  - Interactive distribution boxplots per cluster for any numerical feature.

- **🔮 Real-Time New Customer Predictor**:
  - Classify new incoming customers into segments and receive instant marketing recommendations based on custom inputs (Age, Income, Wine spend, Kids, etc.).

- **💾 Data Export**:
  - One-click CSV download of the complete customer dataset enriched with cluster labels and personas.

---

## 🛠️ Tech Stack

- **Frontend & App Framework**: [Streamlit](https://streamlit.io/)
- **Interactive Data Visualization**: [Plotly](https://plotly.com/python/)
- **Data Manipulation**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (`StandardScaler`, `PCA`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `silhouette_score`)

---

## 📁 Project Structure

```text
Smart-cart-clustering-system/
├── app.py                            # Main Streamlit web application
├── Smart cart clustering system.ipynb # Jupyter Notebook containing EDA & ML experimentation
├── requirements.txt                  # Python dependencies
└── README.md                         # Documentation
```

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ronakjain935/Smart-cart-clustering-system-.git
cd Smart-cart-clustering-system-
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push your repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Connect your GitHub account and select your repository: `Smart-cart-clustering-system-`.
4. Set Main File Path to: `app.py`.
5. Click **Deploy**! Your app will be live on the web in seconds.
