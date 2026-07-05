import cv2
import numpy as np
import pywt
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import time

IMAGE_PATH  = "texture.jpg"
OUTPUT_PATH = "segmentation_output.png"
N_CLUSTERS  = 4
WAVELET     = "db4"
DWT_LEVEL   = 3
BLOCK_SIZE  = 8
RESIZE_TO   = None
COLORMAP    = "tab10"
SHOW_PLOTS  = True
RANDOM_SEED = 42


def load_and_preprocess(image_path, resize_to=None):
    print(f"\n[1/5] Loading image: {image_path}")
    if not os.path.exists(image_path):
        print("  Image not found. Generating a synthetic test image instead.")
        img_color = generate_synthetic_texture_image()
    else:
        img_color = cv2.imread(image_path)
        img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    if resize_to is not None:
        img_color = cv2.resize(img_color, resize_to, interpolation=cv2.INTER_AREA)
        print(f"  Resized to: {resize_to}")
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY).astype(np.float64)
    print(f"  Image shape (H x W): {img_gray.shape}")
    return img_color, img_gray


def generate_synthetic_texture_image(size=512):
    print("  Creating synthetic 4-texture image (512x512)...")
    h, w = size, size
    half = size // 2
    img = np.zeros((h, w, 3), dtype=np.uint8)

    noise = np.random.randint(80, 180, (half, half, 3), dtype=np.uint8)
    img[:half, :half] = noise

    stripe = np.zeros((half, half, 3), dtype=np.uint8)
    for i in range(half):
        val = 200 if (i // 8) % 2 == 0 else 60
        stripe[i, :] = val
    img[:half, half:] = stripe

    checker = np.zeros((half, half, 3), dtype=np.uint8)
    for i in range(half):
        for j in range(half):
            val = 220 if ((i // 16) + (j // 16)) % 2 == 0 else 40
            checker[i, j] = val
    img[half:, :half] = checker

    gradient = np.zeros((half, half, 3), dtype=np.uint8)
    for i in range(half):
        val = int(30 + (i / half) * 200)
        gradient[i, :] = val
    img[half:, half:] = gradient

    return img


def apply_dwt_multilevel(img_gray, wavelet="db4", level=3):
    print(f"\n[2/5] Applying {level}-level 2D DWT (wavelet: {wavelet})")
    coeffs = pywt.wavedec2(img_gray, wavelet=wavelet, level=level)
    detail_levels = []
    for lvl_idx, detail_tuple in enumerate(coeffs[1:], start=1):
        LH, HL, HH = detail_tuple
        detail_levels.append({
            "level": lvl_idx,
            "LH": LH,
            "HL": HL,
            "HH": HH,
            "shape": LH.shape
        })
        print(f"  Level {lvl_idx}: LH/HL/HH shape = {LH.shape}")
    LL = coeffs[0]
    print(f"  LL approximation shape: {LL.shape}")
    return LL, detail_levels, coeffs


def extract_texture_features(img_gray, detail_levels, block_size=8):
    print(f"\n[3/5] Extracting block-based texture features (block_size={block_size})")
    H, W = img_gray.shape
    grid_h = H // block_size
    grid_w = W // block_size
    feature_list = []

    for bh in range(grid_h):
        for bw in range(grid_w):
            feature_vec = []
            for lvl_data in detail_levels:
                scale_factor = 2 ** lvl_data["level"]
                sub_h = lvl_data["LH"].shape[0]
                sub_w = lvl_data["LH"].shape[1]
                r_start = int(bh * block_size / scale_factor)
                r_end   = int((bh + 1) * block_size / scale_factor)
                c_start = int(bw * block_size / scale_factor)
                c_end   = int((bw + 1) * block_size / scale_factor)
                r_start = min(r_start, sub_h - 1)
                r_end   = max(min(r_end, sub_h), r_start + 1)
                c_start = min(c_start, sub_w - 1)
                c_end   = max(min(c_end, sub_w), c_start + 1)
                for subband_name in ["LH", "HL", "HH"]:
                    sub = lvl_data[subband_name][r_start:r_end, c_start:c_end]
                    energy = np.mean(sub ** 2) if sub.size > 0 else 0.0
                    feature_vec.append(energy)
            feature_list.append(feature_vec)

    features = np.array(feature_list, dtype=np.float32)
    print(f"  Block grid: {grid_h} x {grid_w} = {len(feature_list)} blocks")
    print(f"  Feature vector length per block: {features.shape[1]}")
    return features, grid_h, grid_w


def cluster_features(features, n_clusters=4, random_seed=42):
    print(f"\n[4/5] Running K-Means clustering (k={n_clusters})")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    t_start = time.time()
    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=random_seed,
        verbose=0
    )
    labels = kmeans.fit_predict(features_scaled)
    elapsed = time.time() - t_start
    print(f"  Clustering complete in {elapsed:.2f}s")
    print(f"  Inertia: {kmeans.inertia_:.2f}")
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Cluster {u}: {c} blocks ({100*c/len(labels):.1f}%)")
    return labels, kmeans


def build_segmentation_map(labels, grid_h, grid_w, block_size, orig_shape):
    label_grid = labels.reshape(grid_h, grid_w).astype(np.uint8)
    seg_map = cv2.resize(
        label_grid,
        (orig_shape[1], orig_shape[0]),
        interpolation=cv2.INTER_NEAREST
    )
    return seg_map


def visualize_results(img_color, img_gray, seg_map, LL, detail_levels,
                      n_clusters, colormap, output_path, show=True):
    print(f"\n[5/5] Generating visualization → {output_path}")
    cmap = plt.get_cmap(colormap, n_clusters)
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0f0f14")
    title_style = dict(color="white", fontsize=11, fontweight="bold", pad=8)

    def make_ax(pos, title):
        ax = fig.add_subplot(*pos)
        ax.set_title(title, **title_style)
        ax.axis("off")
        ax.set_facecolor("#0f0f14")
        return ax

    ax1 = make_ax((4, 3, 1), "Original Image")
    ax1.imshow(img_color)

    ax2 = make_ax((4, 3, 2), "Grayscale")
    ax2.imshow(img_gray, cmap="gray")

    ax3 = make_ax((4, 3, 3), f"LL Approximation (Level {len(detail_levels)})")
    ax3.imshow(np.abs(LL), cmap="gray")

    lvl1 = detail_levels[-1]

    ax4 = make_ax((4, 3, 4), f"LH — Horizontal Edges (Level {lvl1['level']})")
    ax4.imshow(np.abs(lvl1["LH"]), cmap="hot")
    plt.colorbar(ax4.images[0], ax=ax4, fraction=0.046, pad=0.04)

    ax5 = make_ax((4, 3, 5), f"HL — Vertical Edges (Level {lvl1['level']})")
    ax5.imshow(np.abs(lvl1["HL"]), cmap="hot")
    plt.colorbar(ax5.images[0], ax=ax5, fraction=0.046, pad=0.04)

    ax6 = make_ax((4, 3, 6), f"HH — Diagonal Edges (Level {lvl1['level']})")
    ax6.imshow(np.abs(lvl1["HH"]), cmap="hot")
    plt.colorbar(ax6.images[0], ax=ax6, fraction=0.046, pad=0.04)

    ax7 = fig.add_subplot(4, 3, (7, 9))
    ax7.set_title(f"Segmentation Map — {n_clusters} Texture Classes", **title_style)
    ax7.axis("off")
    im = ax7.imshow(seg_map, cmap=cmap, vmin=0, vmax=n_clusters - 1,
                    interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax7, fraction=0.03, pad=0.02, ticks=range(n_clusters))
    cbar.ax.set_yticklabels([f"Class {i}" for i in range(n_clusters)], color="white")
    cbar.ax.yaxis.set_tick_params(color="white")

    seg_rgb = (cmap(seg_map / max(n_clusters - 1, 1))[:, :, :3] * 255).astype(np.uint8)
    overlay = cv2.addWeighted(img_color, 0.55, seg_rgb, 0.45, 0)

    ax8 = fig.add_subplot(4, 3, (10, 12))
    ax8.set_title("Segmentation Overlay on Original", **title_style)
    ax8.axis("off")
    ax8.set_facecolor("#0f0f14")
    ax8.imshow(overlay)

    fig.suptitle(
        "Texture Segmentation via Discrete Wavelet Transform + K-Means",
        color="white", fontsize=15, fontweight="bold", y=1.01
    )
    plt.tight_layout(pad=1.5)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  Saved output to: {output_path}")
    if show:
        plt.show()
    plt.close()


def main():
    print("=" * 65)
    print("  DWT Texture Segmentation — PC Version")
    print("=" * 65)
    t0 = time.time()
    img_color, img_gray = load_and_preprocess(IMAGE_PATH, resize_to=RESIZE_TO)
    LL, detail_levels, coeffs = apply_dwt_multilevel(
        img_gray, wavelet=WAVELET, level=DWT_LEVEL
    )
    features, grid_h, grid_w = extract_texture_features(
        img_gray, detail_levels, block_size=BLOCK_SIZE
    )
    labels, kmeans = cluster_features(
        features, n_clusters=N_CLUSTERS, random_seed=RANDOM_SEED
    )
    seg_map = build_segmentation_map(
        labels, grid_h, grid_w, BLOCK_SIZE, img_gray.shape
    )
    visualize_results(
        img_color, img_gray, seg_map, LL, detail_levels,
        n_clusters=N_CLUSTERS,
        colormap=COLORMAP,
        output_path=OUTPUT_PATH,
        show=SHOW_PLOTS
    )
    print(f"\n✓ Total time: {time.time() - t0:.2f}s")
    print("=" * 65)


if __name__ == "__main__":
    main()
