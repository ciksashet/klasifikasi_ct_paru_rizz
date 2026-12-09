
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(
    r"C:\Users\ADVAN\Documents\Universitas Sebelas Maret\Universitas Sebelas Maret\Semester 7\Simulasi Pemodelan\based project 2"
)

FEATURE_FILE = BASE_DIR / "Feature_Extraction" / "Extracted_Features.csv"

MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

METADATA_COLUMNS = [
    "patient_id",
    "class_name",
    "class_label",
    "image_id",
    "image_number",
    "noise_level"
]

CLASS_NAMES = {
    0: "Normal",
    1: "Benign",
    2: "Malignant"
}


# =====================================================
# 2. MEMBACA DATASET
# =====================================================

df = pd.read_csv(FEATURE_FILE)

# Menggunakan data tanpa noise
df = df[df["noise_level"] == 0].copy()
df = df.replace([np.inf, -np.inf], np.nan)
print("Jumlah data noise 0%:", len(df))
print("Jumlah pasien:", df["patient_id"].nunique())


# =====================================================
# 3. MENENTUKAN FITUR
# =====================================================

feature_columns = [
    col for col in df.select_dtypes(include="number").columns
    if col not in METADATA_COLUMNS
]

X = df[feature_columns].copy()
y = df["class_label"].astype(int)

print("\nJumlah fitur:", len(feature_columns))
print("Nama fitur:", feature_columns)


# =====================================================
# 4. PEMBAGIAN DATA BERDASARKAN PASIEN
# =====================================================

patient_info = df[
    ["patient_id", "class_label"]
].drop_duplicates()

# Memastikan setiap pasien hanya memiliki satu label
if patient_info["patient_id"].duplicated().any():
    raise ValueError(
        "Ada pasien yang memiliki lebih dari satu label kelas."
    )

train_patients, test_patients = train_test_split(
    patient_info["patient_id"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=patient_info["class_label"]
)

train_mask = df["patient_id"].isin(train_patients)
test_mask = df["patient_id"].isin(test_patients)

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nJumlah pasien training:", len(train_patients))
print("Jumlah pasien testing:", len(test_patients))

print("Jumlah citra training:", len(X_train))
print("Jumlah citra testing:", len(X_test))


# =====================================================
# 5. MEMBANGUN MODEL SVM LINEAR
# =====================================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="linear",
        C=1.0,
        class_weight="balanced",
        decision_function_shape="ovo",
        random_state=RANDOM_STATE
    ))
])


# =====================================================
# 6. TRAINING DAN EVALUASI
# =====================================================

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n======================================")
print("EVALUASI TINGKAT CITRA")
print("======================================")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=["Normal", "Benign", "Malignant"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))


# =====================================================
# 7. EVALUASI TINGKAT PASIEN
# =====================================================

prediction_results = pd.DataFrame({
    "patient_id": df.loc[test_mask, "patient_id"].values,
    "y_true": y_test.values,
    "y_pred": y_pred
})

patient_results = (
    prediction_results
    .groupby("patient_id")
    .agg(
        y_true=("y_true", "first"),
        y_pred=("y_pred", lambda x: x.mode().iloc[0])
    )
    .reset_index()
)

print("\n======================================")
print("EVALUASI TINGKAT PASIEN")
print("======================================")

print(
    "Patient Accuracy:",
    accuracy_score(
        patient_results["y_true"],
        patient_results["y_pred"]
    )
)

print("\nPatient Classification Report:")
print(classification_report(
    patient_results["y_true"],
    patient_results["y_pred"],
    labels=[0, 1, 2],
    target_names=["Normal", "Benign", "Malignant"],
    zero_division=0
))

print("\nPatient Confusion Matrix:")
print(confusion_matrix(
    patient_results["y_true"],
    patient_results["y_pred"],
    labels=[0, 1, 2]
))


# =====================================================
# 8. MENYIMPAN HASIL EVALUASI
# =====================================================

patient_results.to_csv(
    MODEL_DIR / "patient_test_predictions.csv",
    index=False
)

slice_results = prediction_results.copy()
slice_results.to_csv(
    MODEL_DIR / "slice_test_predictions.csv",
    index=False
)


# =====================================================
# 9. MEMBUAT MODEL DEPLOYMENT
# =====================================================

# Setelah evaluasi selesai, model deployment dilatih
# menggunakan seluruh data noise 0%.

deployment_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="linear",
        C=1.0,
        class_weight="balanced",  # Wajib sama dengan model evaluasi!
        decision_function_shape="ovo",
        random_state=RANDOM_STATE
    ))
])

deployment_model.fit(X, y)

joblib.dump(deployment_model, MODEL_DIR / "svm_model.joblib")
joblib.dump(feature_columns, MODEL_DIR / "feature_columns.joblib")

print("\n======================================")
print("MODEL BERHASIL DISIMPAN")
print("======================================")
print("Lokasi:", MODEL_DIR)
print("Model: svm_model.joblib")
print("Fitur: feature_columns.joblib")
