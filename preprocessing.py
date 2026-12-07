
import re
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from collections import defaultdict

# ============================================================
# 1. KONFIGURASI DATASET
# ============================================================

BASE_PROJECT = Path(
    r"C:\Users\ADVAN\Documents\Universitas Sebelas Maret\Universitas Sebelas Maret\Semester 7\Simulasi Pemodelan\based project 2"
)

DATASET_ROOT = BASE_PROJECT / "Dataset"
OUTPUT_ROOT = BASE_PROJECT / "Preprocessed_Lung_CT"

METADATA_CSV = BASE_PROJECT / "Dataset_Metadata.csv"
SUMMARY_CSV = BASE_PROJECT / "Patient_Summary.csv"

IMAGE_SIZE = (256, 256)

# Gaussian noise
NOISE_LEVELS = [0.00, 0.05, 0.10, 0.20]

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

# Pemetaan kategori asli menjadi label numerik
CATEGORY_MAP = {
    "NORMAL": ("Normal", 0),
    "BENGIN": ("Benign", 1),
    "BENIGN": ("Benign", 1),
    "MALIGMNET": ("Malignant", 2),
    "MALIGNANT": ("Malignant", 2)
}

def preprocess_uploaded_image(uploaded_file):
    image = Image.open(uploaded_file).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    return image_array
# ============================================================
# 2. FUNGSI NORMALISASI TEKS DAN PEMBACAAN CSV
# ============================================================

def normalize_text(value):
    """Menyeragamkan teks kategori dan identitas."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_category(value):
    """Menghilangkan spasi dan karakter khusus kategori."""
    value = normalize_text(value).upper()
    return re.sub(r"[^A-Z]", "", value)


def read_metadata_csv(file_path):
    """
    Membaca CSV dengan deteksi delimiter otomatis.
    Mendukung koma, tab, dan titik koma.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"File metadata tidak ditemukan: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=None,
        engine="python",
        dtype=str
    )

    # Membersihkan nama kolom
    df.columns = df.columns.str.strip()

    return df


# ============================================================
# 3. PREPROCESSING CITRA
# ============================================================

def preprocess_image(image_path):

    # Membaca citra dan mengubah menjadi grayscale
    with Image.open(image_path) as img:
        image = img.convert("L")

        # Resize menjadi 256 x 256
        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        image = np.asarray(
            image,
            dtype=np.float32
        )

    # Normalisasi intensitas [0, 1]
    image = image / 255.0

    return image.astype(np.float32)


# ============================================================
# 4. SIMULASI GAUSSIAN NOISE
# ============================================================

def add_gaussian_noise(image, sigma, rng):

    if sigma == 0:
        return image.copy()

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    )

    noisy_image = image + noise

    # Membatasi intensitas pada rentang [0, 1]
    noisy_image = np.clip(
        noisy_image,
        0.0,
        1.0
    )

    return noisy_image.astype(np.float32)


# ============================================================
# 5. MEMBANGUN INDEKS LOKASI CITRA
# ============================================================

def build_image_index(dataset_root):

    """
    Memindai seluruh folder dataset satu kali.
    Hasilnya berupa indeks nama file -> lokasi file.
    """

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_root}"
        )

    image_index = defaultdict(list)

    print("\nMemindai folder dataset...")

    for path in dataset_root.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):

            image_index[path.name.lower()].append(path)

    print(
        f"Total file citra ditemukan: "
        f"{sum(len(v) for v in image_index.values())}"
    )

    return image_index


# ============================================================
# 6. PENCARIAN LOKASI CITRA BERDASARKAN METADATA
# ============================================================

def resolve_image_path(
    image_index,
    image_id,
    patient_id,
    original_folder=""
):

    """
    Prioritas pencarian:
    1. Nama file harus cocok dengan Image_ID.
    2. Folder pasien menjadi petunjuk utama.
    3. Original_Patient_Folder menjadi petunjuk tambahan.

    Jika ditemukan lebih dari satu kandidat yang sama kuat,
    file tidak dipilih secara acak.
    """

    image_id = normalize_text(image_id)
    patient_id = normalize_text(patient_id)
    original_folder = normalize_text(original_folder)

    candidates = image_index.get(
        Path(image_id).name.lower(),
        []
    )

    if len(candidates) == 0:
        return None, "NOT_FOUND"

    # Penilaian kecocokan lokasi
    scored_candidates = []

    for path in candidates:

        parts = [p.lower() for p in path.parts]

        score = 0

        if patient_id.lower() in parts:
            score += 2

        if original_folder:
            if original_folder.lower() in parts:
                score += 3

        scored_candidates.append((score, path))

    # Urutkan berdasarkan kecocokan tertinggi
    scored_candidates.sort(
        key=lambda x: x[0],
        reverse=True
    )

    best_score = scored_candidates[0][0]

    best_candidates = [
        path
        for score, path in scored_candidates
        if score == best_score
    ]

    if len(best_candidates) == 1:
        return best_candidates[0], "OK"

    return None, "AMBIGUOUS"


# ============================================================
# 7. VALIDASI DAN PENGGABUNGAN METADATA
# ============================================================

def prepare_metadata():

    df_meta = read_metadata_csv(METADATA_CSV)
    df_summary = read_metadata_csv(SUMMARY_CSV)

    # Kolom wajib
    required_meta = [
        "Patient_ID",
        "Category",
        "Image_Number",
        "Image_ID"
    ]

    required_summary = [
        "Patient_ID",
        "Original_Patient_Folder"
    ]

    for col in required_meta:

        if col not in df_meta.columns:
            raise ValueError(
                f"Kolom {col} tidak ditemukan di Dataset_Metadata.csv"
            )

    for col in required_summary:

        if col not in df_summary.columns:
            raise ValueError(
                f"Kolom {col} tidak ditemukan di Patient_Summary.csv"
            )

    # Membersihkan nilai metadata
    for col in required_meta:
        df_meta[col] = df_meta[col].apply(normalize_text)

    for col in required_summary:
        df_summary[col] = df_summary[col].apply(normalize_text)

    # Memastikan Patient_ID tidak kosong
    if (df_meta["Patient_ID"] == "").any():
        raise ValueError(
            "Terdapat Patient_ID kosong pada Dataset_Metadata.csv"
        )

    # Memastikan Image_ID tidak kosong
    if (df_meta["Image_ID"] == "").any():
        raise ValueError(
            "Terdapat Image_ID kosong pada Dataset_Metadata.csv"
        )

    # Konversi nomor citra
    df_meta["Image_Number"] = pd.to_numeric(
        df_meta["Image_Number"],
        errors="coerce"
    )

    if df_meta["Image_Number"].isna().any():
        raise ValueError(
            "Terdapat Image_Number yang tidak valid."
        )

    # Normalisasi kategori
    df_meta["Category_Normalized"] = (
        df_meta["Category"].apply(normalize_category)
    )

    # Memeriksa kategori
    unknown_categories = (
        set(df_meta["Category_Normalized"].unique())
        - set(CATEGORY_MAP.keys())
    )

    if unknown_categories:
        raise ValueError(
            f"Kategori tidak dikenali: {unknown_categories}"
        )

    # Memastikan satu pasien hanya memiliki satu kategori
    patient_class_count = (
        df_meta.groupby("Patient_ID")["Category_Normalized"]
        .nunique()
    )

    inconsistent_patients = patient_class_count[
        patient_class_count > 1
    ]

    if not inconsistent_patients.empty:
        raise ValueError(
            "Terdapat pasien dengan kategori berbeda: "
            f"{inconsistent_patients.index.tolist()}"
        )

    # Memeriksa duplikasi identitas citra
    duplicated = df_meta.duplicated(
        subset=["Patient_ID", "Image_ID"],
        keep=False
    )

    if duplicated.any():
        raise ValueError(
            "Terdapat duplikasi kombinasi Patient_ID dan Image_ID."
        )

    # Ringkasan harus memiliki satu baris per pasien
    if df_summary["Patient_ID"].duplicated().any():
        raise ValueError(
            "Patient_Summary.csv memiliki Patient_ID duplikat."
        )

    # Menggabungkan metadata
    df_merged = pd.merge(
        df_meta,
        df_summary[
            ["Patient_ID", "Original_Patient_Folder"]
        ],
        on="Patient_ID",
        how="left",
        validate="many_to_one"
    )

    # Mengurutkan berdasarkan pasien dan nomor citra
    df_merged = df_merged.sort_values(
        by=[
            "Category_Normalized",
            "Patient_ID",
            "Image_Number"
        ]
    ).reset_index(drop=True)

    return df_merged


# ============================================================
# 8. PROSES PREPROCESSING SELURUH PASIEN
# ============================================================

def run_preprocessing():

    df_merged = prepare_metadata()

    image_index = build_image_index(DATASET_ROOT)

    preprocessed_records = []

    total_patients = 0
    total_images = 0
    missing_files = 0
    ambiguous_files = 0
    failed_images = 0

    print("\nMemulai preprocessing...\n")

    # Kelompokkan berdasarkan pasien
    grouped = df_merged.groupby(
        ["Category_Normalized", "Patient_ID"],
        sort=False
    )

    for (raw_category, patient_id), group in grouped:

        std_class, class_label = CATEGORY_MAP[raw_category]

        original_folder = normalize_text(
            group["Original_Patient_Folder"].iloc[0]
        )

        # Menyimpan variasi citra
        image_variations = {
            sigma: []
            for sigma in NOISE_LEVELS
        }

        patient_records = []

        for _, row in group.iterrows():

            image_id = row["Image_ID"]
            image_number = int(row["Image_Number"])

            img_path, status = resolve_image_path(
                image_index=image_index,
                image_id=image_id,
                patient_id=patient_id,
                original_folder=original_folder
            )

            if status == "NOT_FOUND":

                print(
                    f"[TIDAK DITEMUKAN] "
                    f"{patient_id} -> {image_id}"
                )

                missing_files += 1
                continue

            if status == "AMBIGUOUS":

                print(
                    f"[AMBIGU] "
                    f"{patient_id} -> {image_id}"
                )

                ambiguous_files += 1
                continue

            try:

                # Grayscale + resize + normalisasi
                clean_image = preprocess_image(img_path)

                # Simulasi setiap tingkat noise
                for sigma in NOISE_LEVELS:

                    noisy_image = add_gaussian_noise(
                        clean_image,
                        sigma,
                        rng
                    )

                    image_variations[sigma].append(
                        noisy_image
                    )

                patient_records.append({
                    "patient_id": patient_id,
                    "original_folder": original_folder,
                    "raw_category": raw_category,
                    "class_name": std_class,
                    "class_label": class_label,
                    "image_number": image_number,
                    "image_name": image_id,
                    "image_path": str(img_path),
                    "npz_slice_index": len(patient_records)
                })

            except Exception as error:

                print(
                    f"[GAGAL] {img_path}: {error}"
                )

                failed_images += 1

        # Jika tidak ada citra berhasil diproses
        if len(patient_records) == 0:
            continue

        # Membuat folder output per pasien
        output_patient_dir = (
            OUTPUT_ROOT / std_class / patient_id
        )

        output_patient_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Menyusun array dan menyimpan NPZ
        save_data = {}

        for sigma in NOISE_LEVELS:

            if sigma == 0:
                key = "X_noise_0"
            else:
                key = f"X_noise_{int(sigma * 100)}"

            save_data[key] = np.stack(
                image_variations[sigma]
            ).astype(np.float32)

        # Simpan identitas citra agar urutan array tetap diketahui
        save_data["image_ids"] = np.array(
            [record["image_name"] for record in patient_records]
        )

        save_data["image_numbers"] = np.array(
            [record["image_number"] for record in patient_records]
        )

        save_data["patient_id"] = np.array(patient_id)
        save_data["class_name"] = np.array(std_class)
        save_data["class_label"] = np.array(class_label)

        np.savez_compressed(
            output_patient_dir / "preprocessed_images.npz",
            **save_data
        )

        preprocessed_records.extend(patient_records)

        total_patients += 1
        total_images += len(patient_records)

        print(
            f"{patient_id} | {std_class} | "
            f"{len(patient_records)} citra selesai"
        )

    # ========================================================
    # 9. MENYIMPAN METADATA HASIL
    # ========================================================

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_out_df = pd.DataFrame(
        preprocessed_records
    )

    metadata_out_df.to_csv(
        OUTPUT_ROOT / "Preprocessing_Metadata.csv",
        index=False
    )

    # ========================================================
    # 10. RINGKASAN HASIL
    # ========================================================

    print("\n" + "=" * 55)
    print("PREPROCESSING SELESAI")
    print("=" * 55)

    print(f"Total pasien diproses : {total_patients}")
    print(f"Total citra diproses  : {total_images}")
    print(f"File tidak ditemukan  : {missing_files}")
    print(f"File ambigu           : {ambiguous_files}")
    print(f"Citra gagal dibaca    : {failed_images}")

    if not metadata_out_df.empty:

        print("\nDistribusi kelas hasil preprocessing:")

        summary = (
            metadata_out_df.groupby("class_name")
            .agg(
                jumlah_pasien=("patient_id", "nunique"),
                jumlah_citra=("image_name", "count")
            )
        )

        print(summary)

        print("\nTotal pasien per kelas:")
        print(
            metadata_out_df.groupby("class_name")[
                "patient_id"
            ].nunique()
        )

    print("\nTingkat noise:", NOISE_LEVELS)
    print("Ukuran citra :", IMAGE_SIZE)
    print("Lokasi hasil :", OUTPUT_ROOT)


# ============================================================
# 11. EKSEKUSI PROGRAM
# ============================================================

if __name__ == "__main__":
    run_preprocessing()
