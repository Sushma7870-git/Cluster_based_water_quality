import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import scipy.io
import cv2
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA

# -------------------------------
# 1. Load HSI and water mask
# -------------------------------
data = scipy.io.loadmat(r'data/PaviaC/Pavia.mat')

hsi = data['pavia']
water_mask = cv2.imread(r"data\water_mask.png",
                        cv2.IMREAD_GRAYSCALE)
water_mask_bool = water_mask > 0

ys, xs = np.where(water_mask_bool)
water_pixels = hsi[ys, xs, :]

# -------------------------------
# 2. Standardize and PCA
# -------------------------------
scaler = StandardScaler()
water_scaled = scaler.fit_transform(water_pixels)

pca = PCA(n_components=12)
water_pca = pca.fit_transform(water_scaled)

# -------------------------------
# 3. Clustering
# -------------------------------
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(water_pca)

# -------------------------------
# 4. Create class map
# -------------------------------
water_class_map = np.zeros_like(water_mask, dtype=np.int32)
water_class_map[ys, xs] = labels

alpha_mask = np.zeros_like(water_mask, dtype=np.float32)
alpha_mask[ys, xs] = 1.0

cmap = ListedColormap(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])

# Crop to water bounding box
min_y, max_y = ys.min(), ys.max()
min_x, max_x = xs.min(), xs.max()

cropped_class_map = water_class_map[min_y:max_y+1, min_x:max_x+1]
cropped_alpha = alpha_mask[min_y:max_y+1, min_x:max_x+1]

# -------------------------------
# 5. Mean spectra
# -------------------------------
mean_spectra = np.array([
    water_pixels[labels == i].mean(axis=0)
    for i in range(k)
])

wavelengths = 430 + np.arange(hsi.shape[2]) * 4

# -------------------------------
# 6. PUBLICATION-QUALITY 1×2 FIGURE
# -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 9))

# -------------------------------
# (a) Cluster map subplot — MAP WITH INTERNAL COLORBAR
# -------------------------------


from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ax = axes[0]

im = ax.imshow(
    cropped_class_map,
    cmap=cmap,
    alpha=cropped_alpha,
    interpolation='none'
)

# Remove ticks
ax.set_xticks([])
ax.set_yticks([])

# Thin professional border (neatline)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.0)   # <<<<< THIN BORDER
    spine.set_color("black")

ax.set_facecolor("white")

# -----------------------------------------
# COLORBAR *INSIDE* THE MAP BORDER
# -----------------------------------------
cax = inset_axes(
    ax,
    width="4%",          # width of colorbar (relative)
    height="50%",        # height of colorbar
    loc="lower left",    # position inside map
    bbox_to_anchor=(0.02, 0.02, 1, 1),
    bbox_transform=ax.transAxes,
    borderpad=0.5
)

cbar = plt.colorbar(im, cax=cax, ticks=np.arange(0, k+1))
cbar.ax.set_yticklabels([f'Class {i+1}' for i in range(k+1)], fontsize=20)
cbar.ax.tick_params(labelsize=20)


# -------------------------------
# (b) Mean spectra subplot
# -------------------------------
ax2 = axes[1]

for i in range(k):
    ax2.plot(wavelengths, mean_spectra[i], linewidth=2.5, label=f'Class {i+1}')

ax2.set_xlabel("Wavelength (nm)", fontsize=28)
ax2.set_ylabel("Reflectance", fontsize=28)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(fontsize=24)
ax2.tick_params(axis='both', labelsize=24)

# --------------------------------------------------------
# PERFECTLY ALIGNED LABELS (a) and (b)
# --------------------------------------------------------
fig.text(0.25, 0.02, "(a)", ha='center', va='center',
         fontsize=32, fontweight='bold')

fig.text(0.75, 0.02, "(b)", ha='center', va='center',
         fontsize=32, fontweight='bold')

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.show()
