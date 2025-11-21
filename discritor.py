# =========================================================
# Complete Water Turbidity Analysis with Water-Only Interactive Overlay
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.interpolate import interp1d
import cv2
import scipy.io

# ---------------------------------------------------------
# 1. Load HSI and water mask
# ---------------------------------------------------------
data = scipy.io.loadmat(r'data/PaviaC/Pavia.mat')
hsi = data['pavia']
water_mask = cv2.imread(r"data\water_mask.png",
                        cv2.IMREAD_GRAYSCALE)

water_mask_bool = water_mask > 0  # True = water

ys, xs = np.where(water_mask_bool)
water_pixels = hsi[ys, xs, :]
print("Water pixels extracted:", water_pixels.shape)

# ---------------------------------------------------------
# 2. Standardize spectra + PCA
# ---------------------------------------------------------
scaler = StandardScaler()
water_scaled = scaler.fit_transform(water_pixels)

pca = PCA(n_components=12)
water_pca = pca.fit_transform(water_scaled)

# ---------------------------------------------------------
# 3. K-means clustering
# ---------------------------------------------------------
k = 4  # number of clusters
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(water_pca)

# ---------------------------------------------------------
# 4. Create water-class map (cropped)
# ---------------------------------------------------------
water_class_map = np.full(water_mask.shape, 0, dtype=np.int32)
water_class_map[ys, xs] = labels

alpha_mask = np.zeros_like(water_class_map, dtype=np.float32)
alpha_mask[ys, xs] = 1.0

cmap = ListedColormap(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])

min_y, max_y = ys.min(), ys.max()
min_x, max_x = xs.min(), xs.max()
cropped_class_map = water_class_map[min_y:max_y+1, min_x:max_x+1]
cropped_alpha = alpha_mask[min_y:max_y+1, min_x:max_x+1]

plt.figure(figsize=(8,6))
im = plt.imshow(cropped_class_map, cmap=cmap, interpolation='none', alpha=cropped_alpha)
plt.axis('off')
plt.title('Water Quality Class Map', fontsize=12)
cbar = plt.colorbar(im, ticks=np.arange(0, k+1))
cbar.ax.set_yticklabels([f'Class {i+1}' for i in range(k+1)], fontsize=12)
plt.show()

# ---------------------------------------------------------
# 5. Compute mean spectra per cluster
# ---------------------------------------------------------
mean_spectra = np.array([water_pixels[labels == i].mean(axis=0) for i in range(k)])
n_bands = hsi.shape[2]
wavelengths = np.linspace(430, 860, n_bands)  # ROSIS 102 bands

plt.figure(figsize=(10,6))
for i in range(k):
    plt.plot(wavelengths, mean_spectra[i], label=f'Class {i+1}')
plt.xlabel('Wavelength (nm)', fontsize=12)
plt.ylabel('Reflectance (a.u.)', fontsize=12)
plt.title('Mean Spectra per Water Class', fontsize=12)
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------------------------------------
# 6. Turbidity indices functions
# ---------------------------------------------------------
def sample_band(spectrum, target_wl):
    f = interp1d(wavelengths, spectrum, kind='linear', bounds_error=False, fill_value="extrapolate")
    return float(f(target_wl))

def turbidity_index_rbr(spectrum):
    return sample_band(spectrum, 670) / (sample_band(spectrum, 490) + 1e-12)

def turbidity_index_ndti(spectrum):
    R_red = sample_band(spectrum, 670)
    R_green = sample_band(spectrum, 560)
    return (R_red - R_green) / (R_red + R_green + 1e-12)

def turbidity_index_gref(spectrum):
    return sample_band(spectrum, 560)

def turbidity_index_rgr(spectrum):
    R_red = sample_band(spectrum, 670)
    R_green = sample_band(spectrum, 560)
    return R_red / (R_green + 1e-12)

# ---------------------------------------------------------
# 7. Define turbidity indices (UPDATED GREF NORMALIZATION)
# ---------------------------------------------------------

def turbidity_index_rbr(spectrum):
    red_idx  = np.argmin(np.abs(wavelengths - 660))
    blue_idx = np.argmin(np.abs(wavelengths - 490))
    return spectrum[red_idx] / spectrum[blue_idx]


def turbidity_index_ndti(spectrum):
    red_idx  = np.argmin(np.abs(wavelengths - 660))
    green_idx = np.argmin(np.abs(wavelengths - 560))
    return (spectrum[red_idx] - spectrum[green_idx]) / (spectrum[red_idx] + spectrum[green_idx])


def turbidity_index_gref(spectrum):
    """Green reflectance (normalized 0–1)."""
    green_idx = np.argmin(np.abs(wavelengths - 560))
    return spectrum[green_idx] / 1000.0   # <<< FIXED NORMALIZATION


def turbidity_index_rgr(spectrum):
    red_idx  = np.argmin(np.abs(wavelengths - 660))
    green_idx = np.argmin(np.abs(wavelengths - 560))
    return spectrum[red_idx] / spectrum[green_idx]


# ---------------------------------------------------------
# 8. Compute turbidity indices per cluster
# ---------------------------------------------------------

turbidity_rows = []
for i in range(k):
    spectrum = mean_spectra[i]
    turbidity_rows.append({
        "cluster": f"cluster_{i+1}",
        "RBR": turbidity_index_rbr(spectrum),
        "NDTI": turbidity_index_ndti(spectrum),
        "GREF": turbidity_index_gref(spectrum),
        "RGR": turbidity_index_rgr(spectrum)
    })

df_turbidity = pd.DataFrame(turbidity_rows).set_index("cluster")
print("\nTurbidity Indices per Cluster:")
print(df_turbidity)
df_turbidity.to_csv("cluster_turbidity_indices.csv")


# ---------------------------------------------------------
# 9. Compute per-pixel turbidity maps
# ---------------------------------------------------------

RBR_map = np.zeros_like(water_mask, dtype=np.float32)
NDTI_map = np.zeros_like(water_mask, dtype=np.float32)
GREF_map = np.zeros_like(water_mask, dtype=np.float32)
RGR_map = np.zeros_like(water_mask, dtype=np.float32)

for y, x in zip(ys, xs):
    spectrum = hsi[y, x, :]
    RBR_map[y, x]  = turbidity_index_rbr(spectrum)
    NDTI_map[y, x] = turbidity_index_ndti(spectrum)
    GREF_map[y, x] = turbidity_index_gref(spectrum)
    RGR_map[y, x]  = turbidity_index_rgr(spectrum)

# Cropping
RBR_crop = RBR_map[min_y:max_y+1, min_x:max_x+1]
NDTI_crop = NDTI_map[min_y:max_y+1, min_x:max_x+1]
GREF_crop = GREF_map[min_y:max_y+1, min_x:max_x+1]
RGR_crop = RGR_map[min_y:max_y+1, min_x:max_x+1]
alpha_crop = cropped_alpha


# Full names
indices = ["RBR", "NDTI", "GREF", "RGR"]
indices_full = [
    'Red/Blue ratio',
    'Normalized Difference Turbidity Index',
    'Green reflectance',
    'Red/Green ratio'
]

cluster_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


# ---------------------------------------------------------
# 10. Plot turbidity indices per cluster (bar charts)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

labels = ["(a)", "(b)", "(c)", "(d)"]

bar_width = 0.3       # narrow bars
spacing = 0.5         # reduce gap without widening bars

for ax, idx, full_name, lab in zip(axes, indices, indices_full, labels):

    values = df_turbidity[idx].values
    x = np.arange(len(values)) * spacing   # compress positions

    ax.bar(x, values, color=cluster_colors, width=bar_width)

    ax.set_xticks(x)
    ax.set_xticklabels([f"C{i}" for i in range(1, len(values)+1)], fontsize=14)

    ax.set_title(full_name, fontsize=20)

    # Y-label wrapped inside figure
    ax.set_ylabel(idx, fontsize=18, wrap=True)
    ax.yaxis.label.set_wrap(True)

    ax.set_xlabel("Classes", fontsize=18)
    ax.grid(True, linestyle='--', alpha=0.5)

    # subplot label
    ax.text(0.5, -0.40, lab, transform=ax.transAxes,
            ha='center', va='center', fontsize=28, fontweight="bold")

# Reserve extra space for y-labels
plt.subplots_adjust(left=0.15)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()



# ---------------------------------------------------------
# 10. Plot per-pixel turbidity maps with cluster overlay
# ---------------------------------------------------------
turb_maps = [RBR_crop, NDTI_crop, GREF_crop, RGR_crop]
titles = indices_full
k = np.max(cropped_class_map) + 1  # number of clusters

fig, axes = plt.subplots(2, 2, figsize=(14,12))
axes = axes.flatten()

for ax, turb_map, title in zip(axes, turb_maps, titles):
    # water-only pixels
    water_only = np.where(alpha_crop > 0, turb_map, np.nan)
    im = ax.imshow(water_only, cmap='viridis', interpolation='none', alpha=1.0)
    ax.set_title(title, fontsize=12)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # overlay cluster mean turbidity as text
    for i in range(k):
        mask = (cropped_class_map == i)
        if np.any(mask):
            mean_turb = turb_map[mask].mean()
            ys_cluster, xs_cluster = np.where(mask)
            centroid_y = ys_cluster.mean()
            centroid_x = xs_cluster.mean()
            ax.text(centroid_x, centroid_y, f"{mean_turb:.2f}", color='white',
                    fontsize=10, fontweight='bold', ha='center', va='center')

plt.suptitle("Per-Pixel Turbidity Map", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
