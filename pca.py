import numpy as np
import scipy.io
import cv2
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load HSI and water mask
# -------------------------------
data = scipy.io.loadmat(r'data/PaviaC/Pavia.mat')

hsi = data['pavia']
water_mask = cv2.imread(r"data\water_mask.png",cv2.IMREAD_GRAYSCALE)
water_mask_bool = water_mask > 0

# -------------------------------
# 2. Extract water pixel spectra
# -------------------------------
water_indices = np.where(water_mask_bool)
water_pixels = hsi[water_indices[0], water_indices[1], :]

# -------------------------------
# 3. Standardize water pixels
# -------------------------------
scaler = StandardScaler()
water_scaled = scaler.fit_transform(water_pixels)

# -------------------------------
# 4. PCA
# -------------------------------
pca_full = PCA().fit(water_scaled)
explained_variance = pca_full.explained_variance_ratio_
cum_var = np.cumsum(explained_variance)
k_auto = np.searchsorted(cum_var, 0.95) + 1
water_pca = PCA(n_components=k_auto).fit_transform(water_scaled)

# -------------------------------
# 5. KMeans evaluation
# -------------------------------
k_range = range(2, 8)
inertia_list = []
silhouette_list = []
for k in k_range:
    kmeans_tmp = KMeans(n_clusters=k, random_state=42).fit(water_pca)
    inertia_list.append(kmeans_tmp.inertia_)
    silhouette_list.append(silhouette_score(water_pca, kmeans_tmp.labels_))

# -------------------------------
# 6. Plot both in subplots with bottom-center captions
# -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 9))

# --- Top subplot: PCA variance ---
ax = axes[0]
ax.plot(np.arange(1, len(explained_variance)+1), explained_variance*100,
        marker='o', color='tab:blue', linewidth=3, markersize=6, label='Variance per PC')
ax.plot(np.arange(1, len(cum_var)+1), cum_var*100,
        marker='x', color='tab:orange', linewidth=3, markersize=6, label='Cumulative variance')
ax.axhline(95, color='tab:red', linestyle='--', linewidth=3, label='95% variance threshold')

ax.set_xlabel("Principal Component Index", fontsize=28)
ax.set_ylabel("Variance Explained (%)", fontsize=28)
ax.grid(True, linestyle='--', alpha=0.3)
ax.legend(fontsize=24)
ax.tick_params(axis='both', labelsize=24)

# Add subplot label centered below
ax.text(0.5, -0.2, "(a)", transform=ax.transAxes,
        fontsize=32, fontweight='bold', ha='center', va='top')

# --- Bottom subplot: KMeans evaluation ---
ax1 = axes[1]
ax1.plot(k_range, inertia_list, marker='o', color='tab:blue',
         linewidth=3, markersize=8, label='Inertia (Elbow Method)')
ax1.set_xlabel("Number of Clusters (k)", fontsize=28)
ax1.set_ylabel("Sum of Squared Distances (Inertia)", color='tab:blue', fontsize=28)
ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=24)
ax1.tick_params(axis='x', labelsize=24)
ax1.grid(True, linestyle='--', alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(k_range, silhouette_list, marker='x', color='tab:red',
         linewidth=3, markersize=8, label='Silhouette Score')
ax2.set_ylabel("Silhouette Score", color='tab:red', fontsize=28)
ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=24)

# Combine legends
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, fontsize=20, loc='best')

# Add subplot label centered below
ax1.text(0.5, -0.2, "(b)", transform=ax1.transAxes,
         fontsize=32, fontweight='bold', ha='center', va='top')

plt.tight_layout()
plt.show()
