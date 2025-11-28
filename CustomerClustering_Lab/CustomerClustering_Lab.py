import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

sns.set(style="whitegrid", palette="muted")  # сучасний стиль графіків

# === STEP 1: Load CSV ===
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "Mall_Customers.csv")
data = pd.read_csv(CSV_FILE)

print("Dataset shape:", data.shape)
print(data.head(3))

# === STEP 2: Data Cleaning ===
# Remove duplicates
data = data.drop_duplicates()

# Filter unrealistic values
data = data[(data["Age"] > 0) & (data["Age"] <= 100)]
data = data[(data["Annual Income (k$)"] >= 0)]
data = data[(data["Spending Score (1-100)"].between(0, 100))]

# Encode gender
data["Gender_code"] = data["Gender"].map({"Female": 0, "Male": 1})

# Select features
features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = data[features].copy()

# Scale features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# === STEP 3: Exploratory Data Analysis ===
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.histplot(data["Age"], bins=12, kde=True, color="skyblue", ax=axes[0])
axes[0].set_title("Age Distribution")

sns.histplot(data["Annual Income (k$)"], bins=12, kde=True, color="lightgreen", ax=axes[1])
axes[1].set_title("Annual Income Distribution")

sns.histplot(data["Spending Score (1-100)"], bins=12, kde=True, color="salmon", ax=axes[2])
axes[2].set_title("Spending Score Distribution")

plt.tight_layout()
plt.show()

# === STEP 4: Optimal k selection using Elbow and Silhouette ===
k_values = range(2, 11)
inertia_list, silhouette_list = [], []

for k in k_values:
    kmeans = KMeans(n_clusters=k, n_init=15, random_state=123)
    labels = kmeans.fit_predict(X_scaled)
    inertia_list.append(kmeans.inertia_)
    silhouette_list.append(silhouette_score(X_scaled, labels))

# Plot Elbow
plt.figure(figsize=(6, 4))
plt.plot(k_values, inertia_list, 'o-', color='blue')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K")
plt.show()

# Plot Silhouette
plt.figure(figsize=(6, 4))
plt.plot(k_values, silhouette_list, 'o-', color='orange')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis for K")
plt.show()

# Best k based on silhouette
best_k = k_values[np.argmax(silhouette_list)]
print(f"Selected optimal k: {best_k}")

# === STEP 5: Apply KMeans with optimal k ===
kmeans_final = KMeans(n_clusters=best_k, n_init=15, random_state=123)
cluster_labels = kmeans_final.fit_predict(X_scaled)
data["Cluster"] = cluster_labels

# Silhouette score
sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Score for k={best_k}: {sil_score:.3f}")

# Cluster profile
cluster_summary = data.groupby("Cluster")[features].mean().round(2)
print("\nCluster Summary (Mean values):")
print(cluster_summary)

# === STEP 6: PCA visualization ===
pca = PCA(n_components=2, random_state=123)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 5))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels, palette="tab10", s=60, alpha=0.8)
plt.title(f"K-Means Clustering with k={best_k} (PCA projection)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.show()

# Cluster bar chart
cluster_summary.plot(kind="bar", figsize=(8,4), colormap="viridis")
plt.title("Average Feature Values per Cluster")
plt.ylabel("Scaled/Original Values")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# === STEP 7: Save results ===
data.to_csv(os.path.join(HERE, "Mall_Customers_clusters.csv"), index=False)
cluster_summary.to_csv(os.path.join(HERE, "Cluster_Summary.csv"))
print("Results saved.")


import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid", palette="pastel", font_scale=1.1)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df["Age"], bins=15, kde=True, ax=axes[0], color="skyblue")
axes[0].set_title("Розподіл віку")

sns.histplot(df["Annual Income (k$)"], bins=15, kde=True, ax=axes[1], color="lightgreen")
axes[1].set_title("Розподіл річного доходу")

sns.histplot(df["Spending Score (1-100)"], bins=15, kde=True, ax=axes[2], color="salmon")
axes[2].set_title("Розподіл витратного балу")

plt.tight_layout()
plt.show()