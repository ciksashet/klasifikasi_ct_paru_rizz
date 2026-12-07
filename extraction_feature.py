
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern
from skimage.measure import label, regionprops

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_PROJECT = Path(
    r"C:\Users\ADVAN\Documents\Universitas Sebelas Maret"
    r"\Universitas Sebelas Maret\Semester 7"
    r"\Simulasi Pemodelan\based project 2"
)

SEGMENTED_ROOT = BASE_PROJECT / "Segmented_Lung_CT"
OUTPUT_ROOT = BASE_PROJECT / "Feature_Extraction"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Normal", "Benign", "Malignant"]

NOISE_LEVELS = {
    0: "0",
    5: "5",
    10: "10",
    20: "20"
}

# Parameter LBP
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"

# Parameter GLCM
GLCM_LEVELS = 16

GLCM_OFFSETS = [
    (0, 1),    # 0 derajat
    (-1, 1),   # 45 derajat
    (-1, 0),   # 90 derajat
    (-1, -1)   # 135 derajat
]

GLCM_DISTANCES = [1, 2]


# ============================================================
# 2. FIRST-ORDER STATISTICAL FEATURES
# ============================================================

def extract_first_order(image, mask):

    pixels = image[mask].astype(np.float64)

    if len(pixels) == 0:
        return {}

    features = {}

    features["mean"] = np.mean(pixels)
    features["std"] = np.std(pixels)
    features["variance"] = np.var(pixels)
    features["minimum"] = np.min(pixels)
    features["maximum"] = np.max(pixels)

    features["median"] = np.median(pixels)
    features["percentile_25"] = np.percentile(pixels, 25)
    features["percentile_75"] = np.percentile(pixels, 75)

    features["range"] = np.ptp(pixels)

    if len(pixels) > 2:
        features["skewness"] = skew(pixels)
        features["kurtosis"] = kurtosis(pixels)
    else:
        features["skewness"] = 0.0
        features["kurtosis"] = 0.0

    # Entropy histogram intensitas
    hist, _ = np.histogram(
        pixels,
        bins=256,
        range=(0, 1),
        density=False
    )

    probabilities = hist / np.sum(hist)
    probabilities = probabilities[probabilities > 0]

    features["entropy"] = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return features


# ============================================================
# 3. GLCM TEXTURE FEATURES
# ============================================================

def calculate_glcm(image, mask, levels=16, distance=1, offset=(0, 1)):

    # Kuantisasi intensitas ke 0 sampai levels-1
    quantized = np.floor(
        np.clip(image, 0, 1) * (levels - 1)
    ).astype(np.int32)

    dy = offset[0] * distance
    dx = offset[1] * distance

    height, width = image.shape

    y_start = max(0, -dy)
    y_end = min(height, height - dy)

    x_start = max(0, -dx)
    x_end = min(width, width - dx)

    if y_start >= y_end or x_start >= x_end:
        return None

    region_1 = quantized[
        y_start:y_end,
        x_start:x_end
    ]

    region_2 = quantized[
        y_start + dy:y_end + dy,
        x_start + dx:x_end + dx
    ]

    mask_1 = mask[
        y_start:y_end,
        x_start:x_end
    ]

    mask_2 = mask[
        y_start + dy:y_end + dy,
        x_start + dx:x_end + dx
    ]

    valid = mask_1 & mask_2

    if not np.any(valid):
        return None

    values_1 = region_1[valid]
    values_2 = region_2[valid]

    glcm = np.zeros(
        (levels, levels),
        dtype=np.float64
    )

    np.add.at(glcm, (values_1, values_2), 1)

    # Simetriskan matriks
    glcm = glcm + glcm.T

    total = np.sum(glcm)

    if total == 0:
        return None

    return glcm / total


def calculate_glcm_properties(glcm):

    if glcm is None:
        return None

    levels = glcm.shape[0]

    i, j = np.indices((levels, levels))

    contrast = np.sum(glcm * (i - j) ** 2)

    dissimilarity = np.sum(
        glcm * np.abs(i - j)
    )

    homogeneity = np.sum(
        glcm / (1 + (i - j) ** 2)
    )

    asm = np.sum(glcm ** 2)

    energy = np.sqrt(asm)

    # Correlation
    px = np.sum(glcm, axis=1)
    py = np.sum(glcm, axis=0)

    indices = np.arange(levels)

    mean_x = np.sum(indices * px)
    mean_y = np.sum(indices * py)

    std_x = np.sqrt(
        np.sum(((indices - mean_x) ** 2) * px)
    )

    std_y = np.sqrt(
        np.sum(((indices - mean_y) ** 2) * py)
    )

    if std_x > 0 and std_y > 0:
        correlation = np.sum(
            glcm * (
                (i - mean_x) * (j - mean_y)
            )
        ) / (std_x * std_y)
    else:
        correlation = 0.0

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "ASM": asm,
        "energy": energy,
        "correlation": correlation
    }


def extract_glcm_features(image, mask):

    collected = []

    for distance in GLCM_DISTANCES:

        for offset in GLCM_OFFSETS:

            glcm = calculate_glcm(
                image,
                mask,
                levels=GLCM_LEVELS,
                distance=distance,
                offset=offset
            )

            properties = calculate_glcm_properties(glcm)

            if properties is not None:
                collected.append(properties)

    if len(collected) == 0:
        return {}

    # Rata-rata seluruh arah dan jarak
    df = pd.DataFrame(collected)

    return {
        f"GLCM_{column}": df[column].mean()
        for column in df.columns
    }


# ============================================================
# 4. LOCAL BINARY PATTERN FEATURES
# ============================================================

def extract_lbp_features(image, mask):

    image_uint8 = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    lbp = local_binary_pattern(
        image_uint8,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD
    )

    lbp_values = lbp[mask]

    number_of_bins = LBP_POINTS + 2

    hist, _ = np.histogram(
        lbp_values,
        bins=np.arange(number_of_bins + 1)
    )

    hist = hist.astype(np.float64)

    if np.sum(hist) > 0:
        hist /= np.sum(hist)

    return {
        f"LBP_bin_{i}": hist[i]
        for i in range(number_of_bins)
    }

# ============================================================
# 5. SHAPE FEATURES DARI MASK SEGMENTASI
# ============================================================

def extract_shape_features(mask):

    labeled_mask = label(mask)
    regions = regionprops(labeled_mask)

    if len(regions) == 0:
        return {
            "shape_area": 0,
            "shape_perimeter": 0,
            "shape_eccentricity": 0,
            "shape_solidity": 0,
            "shape_extent": 0,
            "shape_component_count": 0
        }

    # Dua komponen terbesar, jika tersedia
    regions = sorted(
        regions,
        key=lambda region: region.area,
        reverse=True
    )[:2]

    total_area = sum(region.area for region in regions)
    total_perimeter = sum(region.perimeter for region in regions)

    return {
        "shape_area": total_area,
        "shape_perimeter": total_perimeter,
        "shape_eccentricity": np.mean(
            [region.eccentricity for region in regions]
        ),
        "shape_solidity": np.mean(
            [region.solidity for region in regions]
        ),
        "shape_extent": np.mean(
            [region.extent for region in regions]
        ),
        "shape_component_count": len(regions)
    }


# ============================================================
# 6. EKSTRAKSI SEMUA FITUR UNTUK SATU CITRA
# ============================================================

def extract_all_features(image, mask):

    mask = mask.astype(bool)

    if not np.any(mask):
        return None

    features = {}

    features.update(
        extract_first_order(image, mask)
    )

    features.update(
        extract_glcm_features(image, mask)
    )

    features.update(
        extract_lbp_features(image, mask)
    )

    features.update(
        extract_shape_features(mask)
    )

    return features



# ============================================================
# 7. MEMBACA DATASET HASIL SEGMENTASI
# ============================================================

def run_feature_extraction():

    all_features = []

    for class_name in CLASSES:

        class_folder = SEGMENTED_ROOT / class_name

        if not class_folder.exists():
            print(f"[WARNING] Folder tidak ditemukan: {class_folder}")
            continue

        patient_folders = sorted(
            [folder for folder in class_folder.iterdir() if folder.is_dir()]
        )

        for patient_folder in patient_folders:

            npz_path = patient_folder / "segmented_images.npz"

            if not npz_path.exists():
                print(f"[WARNING] File tidak ditemukan: {npz_path}")
                continue

            data = np.load(npz_path, allow_pickle=True)

            try:
                patient_id = str(data["patient_id"].item())
                class_label = int(data["class_label"].item())

                image_ids = data["image_ids"]
                image_numbers = data["image_numbers"]

                print(
                    f"Memproses {class_name} | "
                    f"Patient: {patient_id}"
                )

                for noise_level in NOISE_LEVELS:

                    image_key = f"X_segmented_noise_{noise_level}"
                    mask_key = f"M_noise_{noise_level}"

                    if image_key not in data or mask_key not in data:
                        print(
                            f"[WARNING] Key tidak ditemukan: "
                            f"{image_key} / {mask_key}"
                        )
                        continue

                    images = data[image_key]
                    masks = data[mask_key]

                    if len(images) != len(masks):
                        print(
                            f"[WARNING] Jumlah citra dan mask berbeda: "
                            f"{patient_id}"
                        )
                        continue

                    for index, (image, mask) in enumerate(
                        zip(images, masks)
                    ):

                        features = extract_all_features(
                            image,
                            mask
                        )

                        if features is None:
                            continue

                        features["patient_id"] = patient_id
                        features["class_name"] = class_name
                        features["class_label"] = class_label

                        features["image_id"] = str(
                            image_ids[index]
                        )

                        features["image_number"] = int(
                            image_numbers[index]
                        )

                        features["noise_level"] = int(
                            noise_level
                        )

                        all_features.append(features)

            finally:
                data.close()

    # ========================================================
    # 8. MENYIMPAN HASIL
    # ========================================================

    if not all_features:
        print("[ERROR] Tidak ada fitur yang berhasil diekstraksi.")
        return

    features_df = pd.DataFrame(all_features)

    metadata_columns = [
        "patient_id",
        "class_name",
        "class_label",
        "image_id",
        "image_number",
        "noise_level"
    ]

    feature_columns = [
        column for column in features_df.columns
        if column not in metadata_columns
    ]

    features_df = features_df[
        metadata_columns + feature_columns
    ]

    output_file = OUTPUT_ROOT / "Extracted_Features.csv"

    features_df.to_csv(
        output_file,
        index=False
    )

    print("\n======================================")
    print("EKSTRAKSI FITUR SELESAI")
    print("======================================")

    print("Jumlah baris:", len(features_df))
    print("Jumlah fitur:", len(feature_columns))
    print("Jumlah pasien:", features_df["patient_id"].nunique())

    print("\nDistribusi kelas:")
    print(features_df.groupby("class_name")["patient_id"].nunique())

    print("\nDistribusi noise:")
    print(features_df["noise_level"].value_counts().sort_index())

    print("\nFile tersimpan di:")
    print(output_file)


# ============================================================
# 9. MENJALANKAN PROGRAM UTAMA
# ============================================================

if __name__ == "__main__":
    run_feature_extraction()
