
import numpy as np
import pandas as pd

from pathlib import Path
from scipy import ndimage
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_PROJECT = Path(
    r"C:\Users\ADVAN\Documents\Universitas Sebelas Maret\Universitas Sebelas Maret\Semester 7\Simulasi Pemodelan\based project 2"
)

INPUT_ROOT = BASE_PROJECT / "Preprocessed_Lung_CT"
OUTPUT_ROOT = BASE_PROJECT / "Segmented_Lung_CT"

NOISE_LEVELS = [0, 5, 10, 20]

# Ambang segmentasi dihitung otomatis menggunakan metode Otsu

MIN_LUNG_AREA = 100

# Ukuran struktur morfologi
OPENING_RADIUS = 2
CLOSING_RADIUS = 5

# Maksimal komponen paru yang dipertahankan
MAX_LUNG_COMPONENTS = 2


# ============================================================
# 2. STRUCTURING ELEMENT
# ============================================================

def create_disk(radius):

    y, x = np.ogrid[
        -radius:radius + 1,
        -radius:radius + 1
    ]

    return (x**2 + y**2) <= radius**2


# ============================================================
# 3. MENGAMBIL KOMPONEN TERBESAR
# ============================================================

def keep_largest_component(binary_mask):

    labeled = label(binary_mask)

    regions = regionprops(labeled)

    if len(regions) == 0:
        return np.zeros_like(binary_mask, dtype=bool)

    largest_region = max(
        regions,
        key=lambda region: region.area
    )

    return labeled == largest_region.label


# ============================================================
# 4. BODY EXTRACTION
# ============================================================

def extract_body_mask(image):

    # Menghitung ambang Otsu dari histogram intensitas citra
    finite_pixels = image[np.isfinite(image)]

    if finite_pixels.size == 0:
        return np.zeros_like(image, dtype=bool)

    body_threshold = threshold_otsu(finite_pixels)

    # Memisahkan tubuh dari background menggunakan ambang Otsu
    body_candidate = np.isfinite(image) & (image > body_threshold)

    # Menghilangkan komponen kecil
    body_candidate = ndimage.binary_opening(
        body_candidate,
        structure=create_disk(2)
    )

    # Mengambil komponen tubuh terbesar
    body_mask = keep_largest_component(body_candidate)

    # Mengisi lubang pada tubuh
    body_mask = ndimage.binary_fill_holes(body_mask)

    return body_mask


# ============================================================
# 5. SEGMENTASI PARU-PARU
# ============================================================

def segment_lung(image):

    # --------------------------------------------------------
    # A. Body extraction
    # --------------------------------------------------------

    body_mask = extract_body_mask(image)

    body_area = np.sum(body_mask)

    if body_area == 0:

        empty_mask = np.zeros_like(
            image,
            dtype=bool
        )

        return empty_mask, False, 0

    # --------------------------------------------------------
    # B. Thresholding area paru-paru menggunakan Otsu
    # --------------------------------------------------------

    # Ambang Otsu dihitung hanya dari piksel di dalam body mask,
    # sehingga histogram background tidak memengaruhi ambang paru.
    body_pixels = image[body_mask]
    body_pixels = body_pixels[np.isfinite(body_pixels)]

    if body_pixels.size == 0:
        empty_mask = np.zeros_like(image, dtype=bool)
        return empty_mask, False, 0

    lung_threshold = threshold_otsu(body_pixels)

    # Area paru memiliki intensitas lebih rendah daripada jaringan
    lung_candidate = (
        body_mask &
        np.isfinite(image) &
        (image < lung_threshold)
    )

    # --------------------------------------------------------
    # C. Morphological opening
    # --------------------------------------------------------

    lung_candidate = ndimage.binary_opening(
        lung_candidate,
        structure=create_disk(OPENING_RADIUS)
    )

    # --------------------------------------------------------
    # D. Morphological closing
    # --------------------------------------------------------

    lung_candidate = ndimage.binary_closing(
        lung_candidate,
        structure=create_disk(CLOSING_RADIUS)
    )

    # --------------------------------------------------------
    # E. Connected component analysis
    # --------------------------------------------------------

    labeled = label(lung_candidate)

    regions = regionprops(labeled)

    # Menghilangkan komponen yang terlalu kecil
    valid_regions = [
        region
        for region in regions
        if region.area >= MIN_LUNG_AREA
    ]

    # Urutkan berdasarkan luas area
    valid_regions = sorted(
        valid_regions,
        key=lambda region: region.area,
        reverse=True
    )

    # Ambil maksimal dua komponen terbesar
    selected_regions = valid_regions[
        :MAX_LUNG_COMPONENTS
    ]

    lung_mask = np.zeros_like(
        image,
        dtype=bool
    )

    for region in selected_regions:

        lung_mask[
            labeled == region.label
        ] = True

    # --------------------------------------------------------
    # F. Validasi sederhana hasil segmentasi
    # --------------------------------------------------------

    lung_area = np.sum(lung_mask)

    coverage = lung_area / body_area

    # Mask dianggap berhasil jika memiliki area yang masuk akal
    segmentation_success = (
        lung_area >= MIN_LUNG_AREA
        and 0.01 <= coverage <= 0.80
    )

    return lung_mask, segmentation_success, len(selected_regions)


# ============================================================
# 6. MENERAPKAN MASK PADA CITRA
# ============================================================

def apply_lung_mask(image, mask):

    segmented_image = image.copy()

    segmented_image[~mask] = 0.0

    return segmented_image.astype(np.float32)


# ============================================================
# 7. PROSES SATU PASIEN
# ============================================================

def process_patient(npz_path, output_dir):

    data = np.load(
        npz_path,
        allow_pickle=False
    )

    patient_id = str(data["patient_id"].item())
    class_name = str(data["class_name"].item())
    class_label = int(data["class_label"].item())

    image_ids = data["image_ids"]
    image_numbers = data["image_numbers"]

    save_data = {}

    records = []

    for noise_level in NOISE_LEVELS:

        # Nama array input
        input_key = f"X_noise_{noise_level}"

        if input_key not in data:
            print(
                f"[SKIP] {patient_id}: "
                f"{input_key} tidak ditemukan"
            )
            continue

        images = data[input_key]

        segmented_images = []
        masks = []

        for index, image in enumerate(images):

            # Segmentasi masing-masing kondisi noise
            lung_mask, success, component_count = (
                segment_lung(image)
            )

            # Terapkan mask
            segmented_image = apply_lung_mask(
                image,
                lung_mask
            )

            segmented_images.append(
                segmented_image
            )

            masks.append(
                lung_mask.astype(np.uint8)
            )

            # Statistik segmentasi
            lung_area = int(np.sum(lung_mask))

            records.append({

                "patient_id": patient_id,
                "class_name": class_name,
                "class_label": class_label,

                "image_id": str(image_ids[index]),
                "image_number": int(image_numbers[index]),

                "noise_level": noise_level / 100,

                "lung_area": lung_area,

                "lung_area_percentage": (
                    lung_area / image.size * 100
                ),

                "component_count": component_count,

                "segmentation_success": success
            })

        # Simpan hasil citra dan mask
        save_data[
            f"X_segmented_noise_{noise_level}"
        ] = np.stack(
            segmented_images
        ).astype(np.float32)

        save_data[
            f"M_noise_{noise_level}"
        ] = np.stack(
            masks
        ).astype(np.uint8)

    # Simpan metadata pasien
    save_data["patient_id"] = np.array(patient_id)
    save_data["class_name"] = np.array(class_name)
    save_data["class_label"] = np.array(class_label)

    save_data["image_ids"] = image_ids
    save_data["image_numbers"] = image_numbers

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_dir / "segmented_images.npz",
        **save_data
    )

    return records


# ============================================================
# 8. PROSES SELURUH DATASET
# ============================================================

def run_segmentation():

    all_records = []

    total_patients = 0
    total_images = 0

    classes = [
        "Normal",
        "Benign",
        "Malignant"
    ]

    print("\nMemulai segmentasi paru-paru...\n")

    for class_name in classes:

        class_dir = INPUT_ROOT / class_name

        if not class_dir.exists():
            print(
                f"[PERINGATAN] Folder tidak ditemukan: "
                f"{class_dir}"
            )
            continue

        patient_dirs = sorted([
            path
            for path in class_dir.iterdir()
            if path.is_dir()
        ])

        for patient_dir in patient_dirs:

            npz_path = (
                patient_dir / "preprocessed_images.npz"
            )

            if not npz_path.exists():
                print(
                    f"[SKIP] File tidak ditemukan: {npz_path}"
                )
                continue

            output_dir = (
                OUTPUT_ROOT /
                class_name /
                patient_dir.name
            )

            try:

                patient_records = process_patient(
                    npz_path,
                    output_dir
                )

                all_records.extend(patient_records)

                total_patients += 1

                total_images += len(
                    patient_records
                )

                print(
                    f"{patient_dir.name} | "
                    f"{class_name} | "
                    f"{len(patient_records)} hasil segmentasi"
                )

            except Exception as error:

                print(
                    f"[ERROR] {patient_dir.name}: {error}"
                )

    # ========================================================
    # 9. MENYIMPAN METADATA SEGMENTASI
    # ========================================================

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    df_results = pd.DataFrame(all_records)

    df_results.to_csv(
        OUTPUT_ROOT / "Segmentation_Metadata.csv",
        index=False
    )

    # ========================================================
    # 10. RINGKASAN HASIL
    # ========================================================

    print("\n" + "=" * 55)
    print("SEGMENTASI SELESAI")
    print("=" * 55)

    print("Total pasien diproses :", total_patients)
    print("Total hasil segmentasi:", total_images)

    if not df_results.empty:

        print("\nKeberhasilan segmentasi:")

        print(
            df_results.groupby(
                ["class_name", "noise_level"]
            )["segmentation_success"]
            .agg(
                total="count",
                berhasil="sum"
            )
        )

        print("\nRata-rata luas paru:")

        print(
            df_results.groupby(
                ["class_name", "noise_level"]
            )["lung_area_percentage"]
            .mean()
        )

    print("\nLokasi hasil:", OUTPUT_ROOT)


# ============================================================
# 11. EKSEKUSI
# ============================================================

if __name__ == "__main__":
    run_segmentation()
