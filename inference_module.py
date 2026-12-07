
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import preprocess_uploaded_image
from segmentation import segment_lung, apply_lung_mask
from extraction_feature import extract_all_features


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "svm_model.joblib"
FEATURE_PATH = BASE_DIR / "model" / "feature_columns.joblib"


def load_model():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    return model, feature_columns


def classify_uploaded_image(uploaded_file, model, feature_columns):

    # 1. Preprocessing
    image = preprocess_uploaded_image(uploaded_file)

    # 2. Segmentasi paru
    lung_mask, success, component_count = segment_lung(image)

    if not success:
        raise ValueError(
            "Segmentasi paru gagal. "
            "Coba gunakan citra CT lain."
        )

    # 3. Menerapkan lung mask
    segmented_image = apply_lung_mask(
        image,
        lung_mask
    )

    # 4. Ekstraksi fitur
    features = extract_all_features(
        segmented_image,
        lung_mask
    )

    # 5. Memastikan semua fitur tersedia
    missing_features = [
        col for col in feature_columns
        if col not in features
    ]

    if missing_features:
        raise ValueError(
            f"Fitur tidak lengkap: {missing_features}"
        )

    # 6. Menyesuaikan urutan fitur dengan model training
    input_data = pd.DataFrame(
        [[features[col] for col in feature_columns]],
        columns=feature_columns
    )

    # 7. Prediksi SVM
    prediction = int(model.predict(input_data)[0])

    class_names = {
        0: "Normal",
        1: "Benign",
        2: "Malignant"
    }

    result = class_names[prediction]

    return {
        "original_image": image,
        "segmented_image": segmented_image,
        "lung_mask": lung_mask,
        "features": input_data,
        "prediction": result,
        "component_count": component_count
    }
