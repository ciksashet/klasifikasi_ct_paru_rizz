import numpy as np
import streamlit as st
from PIL import Image
from io import BytesIO

from inference_module import load_model, classify_uploaded_image

#kustomisasi warna
st.markdown("""
    <style>
    /* Menambahkan latar belakang gelombang SVG di area utama */
    [data-testid="stAppViewContainer"] {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 320'%3E%3Cpath fill='%230284C7' fill-opacity='0.08' d='M0,192L48,197.3C96,203,192,213,288,229.3C384,245,480,267,576,250.7C672,235,768,181,864,181.3C960,181,1056,235,1152,234.7C1248,235,1344,181,1392,154.7L1440,128L1440,320L1392,320C1344,320,1248,320,1152,320C1056,320,960,320,864,320C768,320,672,320,576,320C480,320,384,320,288,320C192,320,96,320,48,320L0,320Z'%3E%3C/path%3E%3Cpath fill='%230284C7' fill-opacity='0.14' d='M0,256L60,245.3C120,235,240,213,360,213.3C480,213,600,235,720,245.3C840,256,960,256,1080,234.7C1200,213,1320,171,1380,149.3L1440,128L1440,320L1380,320C1320,320,1200,320,1080,320C960,320,840,320,720,320C600,320,480,320,360,320C240,320,120,320,60,320L0,320Z'%3E%3C/path%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: bottom;
        background-size: 100% auto;
        background-attachment: fixed;
    }

    /* Membuat header atas transparan agar menyatu dengan latar */
    [data-testid="stHeader"] {
        background-color: rgba(189, 100, 158, 0);
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="LungCT Classifier by Rizal",
    #page_icon="🫁",
    layout="wide"
)


# KUSTOM CSS
st.markdown("""
    <style>
    /* Mengubah tampilan kartu metric agar lebih menonjol */
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.1);
    }

    /* Membuat tombol utama lebih membulat dan modern */
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        transition: all 0.2s ease-in-out;
    }

    /* Mengubah gaya gambar hasil segmentasi agar sudutnya melengkung */
    div[data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    </style>
""", unsafe_allow_html=True)

#garis pemisah

def custom_divider():
    st.markdown(
        '<hr style="border: none; height: 2px; background: linear-gradient(90deg, #9E4408, transparent); margin: 1.5rem 0;">',
        unsafe_allow_html=True
    )


custom_divider()
# ============================================================
# 2. MEMUAT MODEL
# ============================================================

@st.cache_resource
def get_model():
    return load_model()


# ============================================================
# 3. HEADER
# ============================================================

st.title("Sistem Klasifikasi Citra CT Paru - Tugas Besar")

st.caption(
    "Mata Kuliah Simulasi & Pemodelan Fisika")
          
custom_divider()


# ============================================================
# 4. SIDEBAR NAVIGASI
# ============================================================

#Sidebar
st.html("""
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 320'%3E%3Cpath fill='%230284C7' fill-opacity='0.08' d='M0,192L48,197.3C96,203,192,213,288,229.3C384,245,480,267,576,250.7C672,235,768,181,864,181.3C960,181,1056,235,1152,234.7C1248,235,1344,181,1392,154.7L1440,128L1440,320L1392,320C1344,320,1248,320,1152,320C1056,320,960,320,864,320C768,320,672,320,576,320C480,320,384,320,288,320C192,320,96,320,48,320L0,320Z'%3E%3C/path%3E%3Cpath fill='%230284C7' fill-opacity='0.14' d='M0,256L60,245.3C120,235,240,213,360,213.3C480,213,600,235,720,245.3C840,256,960,256,1080,234.7C1200,213,1320,171,1380,149.3L1440,128L1440,320L1380,320C1320,320,1200,320,1080,320C960,320,840,320,720,320C600,320,480,320,360,320C240,320,120,320,60,320L0,320Z'%3E%3C/path%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: bottom;
    background-size: 100% auto;
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background-color: rgba(189, 100, 158, 0);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        135deg,
        #b8bcc2 0%,
        #e2e5e9 25%,
        #ffffff 45%,
        #c5c9d0 65%,
        #9da2aa 85%,
        #d8dce2 100%
    );
    border-right: 1px solid rgba(255, 255, 255, 0.85);
    box-shadow: 4px 0 18px rgba(0, 0, 0, 0.12);
    overflow: hidden;
    position: relative;
}

[data-testid="stSidebar"]::before {
    content: "";
    position: absolute;
    top: 0;
    left: -150%;
    width: 150%;
    height: 100%;
    background: linear-gradient(
        115deg,
        rgba(255, 255, 255, 0) 30%,
        rgba(255, 255, 255, 0.65) 50%,
        rgba(255, 255, 255, 0) 70%
    );
    transform: skewX(-20deg);
    animation: kilauSilver 4.5s infinite ease-in-out;
    pointer-events: none;
    z-index: 1;
}

@keyframes kilauSilver {
    0% { left: -150%; }
    50% { left: 150%; }
    100% { left: 150%; }
}

[data-testid="stSidebar"] * {
    color: #1e242b !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: rgba(255, 255, 255, 0.55);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 15px 20px;
    border-radius: 12px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.1);
}

div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    padding: 0.6rem 1.2rem;
    transition: all 0.2s ease-in-out;
}

div[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.15);
}

/* Tepian border*/

/* Mengubah tepian (border) dan latar area unggah file (File Uploader) */
[data-testid="stFileUploaderDropzone"] {
    border: 2px solid #9E4408 !important; /* Ganti 'dashed' dengan 'solid' jika ingin garis lurus */
    border-radius: 14px !important;
    background-color: rgba(2, 132, 199, 0.04) !important;
    transition: all 0.25s ease-in-out;
}

/* Efek saat kursor diarahkan (hover) atau saat file diseret ke dalam kotak */
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #07ED63 !important;
    background-color: rgba(189, 100, 158, 0.07) !important;
    box-shadow: 0 4px 16px rgba(189, 100, 158, 0.15);
}

/* Mengubah tepian tombol "Upload" kecil di dalamnya */
[data-testid="stFileUploaderDropzone"] button {
    border: 1px solid #0284C7 !important;
    border-radius: 8px !important;
    color: #0284C7 !important;
    transition: all 0.2s ease-in-out;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background-color: #0284C7 !important;
    color: #ffffff !important;
}

/* WARNA KOTAK*/

/* 1. Mengubah warna kotak st.success (Hijau -> contoh: Biru Teal / Cyan) */
div[data-testid="stAlert"]:has(div[data-testid="stMarkdownContainer"]) {
    border-radius: 12px !important;
}

/* Target khusus st.success (Hijau) */
div[data-testid="stNotification"][kind="success"],
div[data-testid="stAlert"] div[role="alert"]:has(svg[data-testid="stAlertSuccessIcon"]),
div[data-testid="stAlert"]:has(svg[aria-label="Success"]) {
    background-color: rgba(2, 132, 199, 0.12) !important;
    border: 1px solid #0284C7 !important;
    color: #0369A1 !important;
}

/* Target khusus st.warning (Kuning -> contoh: Oranye Hangat) */
div[data-testid="stNotification"][kind="warning"],
div[data-testid="stAlert"] div[role="alert"]:has(svg[data-testid="stAlertWarningIcon"]),
div[data-testid="stAlert"]:has(svg[aria-label="Warning"]) {
    background-color: rgba(234, 88, 12, 0.12) !important;
    border: 1px solid #EA580C !important;
    color: #9A3412 !important;
}

/* Target khusus st.error (Merah -> contoh: Ungu Magenta / Crimson) */
div[data-testid="stNotification"][kind="error"],
div[data-testid="stAlert"] div[role="alert"]:has(svg[data-testid="stAlertErrorIcon"]),
div[data-testid="stAlert"]:has(svg[aria-label="Error"]) {
    background-color: rgba(190, 18, 60, 0.12) !important;
    border: 1px solid #BE123C !important;
    color: #9F1239 !important;
}
</style>
""")



with st.sidebar:
    st.markdown("## LungCT")
    st.caption("Sistem Klasifikasi Citra CT Paru")
    st.divider()

    # Mengganti st.radio dengan tombol kapsul modern
    menu = st.segmented_control(
        "Menu Navigasi",
        ["Klasifikasi CT", "Informasi model klasifikasi"],
        default="Klasifikasi CT",
        selection_mode="single",
        width="stretch"
    )
    # Jaga-jaga jika pengguna mengklik ulang tombol aktif sehingga nilainya None
    if menu is None:
        menu = "Klasifikasi CT"

    st.divider()

    # Membungkus keterangan model dalam kotak berbingkai rapi
    with st.container(border=True):
        st.markdown("**Spesifikasi Sistem**")
        st.caption(" Project Based - Tugas Besar")
        st.caption(" Rizal Ahmad Firdaus (M0223066)")
        st.caption(" Model: SVM Linear")

# ============================================================
# 5. DASHBOARD
# ============================================================

# if menu == "Dashboard":

#     st.subheader("Dashboard")

#     col1, col2, col3 = st.columns(3)

#     col1.metric(
#         "Algoritma",
#         "SVM Linear"
#     )

#     col2.metric(
#         "Jumlah Kelas",
#         "3"
#     )

#     col3.metric(
#         "Tingkat Noise",
#         "0%"
#     )

#     custom_divider()

#     st.markdown("### Tentang Aplikasi")

#     st.write(
#         """
#         LungCT Classifier merupakan aplikasi prototipe
#         penelitian yang dikembangkan untuk melakukan
#         klasifikasi citra CT paru ke dalam tiga kategori,
#         yaitu Normal, Benign, dan Malignant.

#         Sistem menggunakan tahapan preprocessing citra,
#         segmentasi paru, ekstraksi fitur citra, dan
#         klasifikasi menggunakan algoritma
#         Support Vector Machine (SVM) Linear.
#         """
#     )

#     st.markdown("### Alur Pengolahan Citra")

#     steps = [
#         "Upload citra CT paru",
#         "Preprocessing citra (grayscale, resize, normalisasi)",
#         "Segmentasi paru",
#         "Ekstraksi 34 fitur citra",
#         "Klasifikasi menggunakan SVM Linear Balanced",
#         "Menampilkan hasil klasifikasi"
#     ]

#     for i, step in enumerate(steps, start=1):
#         st.write(f"**{i}.** {step}")

#     custom_divider()

   

# ============================================================
# 6. KLASIFIKASI CITRA CT
# ============================================================

if menu == "Klasifikasi CT":

    st.subheader("Klasifikasi citra CT paru")

    # st.write(
    #     "Unggah citra CT paru untuk dilakukan "
    #     "preprocessing, segmentasi, ekstraksi fitur, "
    #     "dan klasifikasi menggunakan model SVM."
    # )

    uploaded_file = st.file_uploader(
        "Unggah citra CT paru",
        type=["png", "jpg", "jpeg"],
        help="Format yang didukung: PNG, JPG, dan JPEG."
    )

    if uploaded_file is not None:

        # Membaca file upload
        file_bytes = uploaded_file.getvalue()

        image = Image.open(
            BytesIO(file_bytes)
        )

        original_mode = image.mode
        original_size = image.size

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Citra input")

            st.image(
                image,
                caption="Citra CT paru yang diunggah",
                use_container_width=True
            )

        with col2:

            st.markdown("#### detail citra")

            st.write(f"**Nama file:** {uploaded_file.name}")

            st.write(
                f"**Ukuran:** {original_size[0]} × "
                f"{original_size[1]} piksel"
            )

            st.write(
                f"**Mode warna:** {original_mode}"
            )

            st.write(
                f"**Format:** {image.format}"
            )

        custom_divider()

        # Tombol proses klasifikasi
        if st.button(
            "Classify this image",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Sedang memproses...."
                ):

                    # Memuat model dan daftar fitur
                    model, feature_columns = get_model()

                    # Menjalankan seluruh pipeline inferensi
                    result = classify_uploaded_image(
                        BytesIO(file_bytes),
                        model,
                        feature_columns
                    )

                st.success(
                    "Proses klasifikasi telah diselesaikan."
                )

                custom_divider()

                # ----------------------------------------
                # HASIL KLASIFIKASI
                # ----------------------------------------

                st.markdown("### Hasil klasifikasi")

                prediction = result["prediction"]

                if prediction == "Normal":

                    st.success(
                        f"**Hasil prediksi: {prediction}**"
                    )

                elif prediction == "Benign":

                    st.warning(
                        f"**Hasil prediksi: {prediction}**"
                    )

                elif prediction == "Malignant":

                    st.error(
                        f"**Hasil prediksi: {prediction}**"
                    )

                st.caption(
                    "hasil pre-trained svm "
                
                )

                custom_divider()

                # ----------------------------------------
                # HASIL SEGMENTASI
                # ----------------------------------------

                st.markdown("### Hasil Pengolahan Citra")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.markdown("#### Citra Asli")

                    st.image(
                        result["original_image"],
                        use_container_width=True,
                        clamp=True
                    )

                with col2:

                    st.markdown("#### Hasil Segmentasi")

                    st.image(
                        result["segmented_image"],
                        use_container_width=True,
                        clamp=True
                    )

                with col3:
                
                    st.markdown("#### Lung Mask")
                
                    mask_display = (
                        np.array(result["lung_mask"]) > 0
                    ).astype(np.uint8) * 255
                
                    st.image(
                        mask_display,
                        caption="Lung Mask",
                        use_container_width=True,
                        clamp=True
                    )
                

                st.write(
                    "**Jumlah komponen segmentasi:**",
                    result["component_count"]
                )

                custom_divider()

                # ----------------------------------------
                # INFORMASI FITUR
                # ----------------------------------------

                with st.expander(
                    "Lihat 34 fitur hasil ekstraksi"
                ):

                    st.dataframe(
                        result["features"].T.rename(
                            columns={0: "Nilai"}
                        ),
                        use_container_width=True
                    )

                

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat memproses citra: {e}"
                )

                st.warning(
                    """
                    Periksa kembali format citra, keberhasilan
                    segmentasi, kesesuaian fitur.
                    """
                )

    #else:

        #st.info(
           # "Silakan unggah citra CT paru terlebih dahulu."
      #  )


# ============================================================
# 7. INFORMASI MODEL
# ============================================================

elif menu == "Informasi model klasifikasi":

    st.subheader("Informasi model sistem klasifikasi")

    st.markdown("### Algoritma")

    st.write(
        """
        Model klasifikasi menggunakan Support Vector Machine
        (SVM) dengan kernel Linear dan strategi One-vs-One
        untuk klasifikasi tiga kelas.
        """
    )

    st.markdown("### Konfigurasi Model")

    model_information = {
        "Algoritma": "pre-trained support vector machine (SVM)",
        "Kernel": "Linear",
        "Jumlah Kelas": "3"
    }

    for key, value in model_information.items():

        col1, col2 = st.columns([1, 2])

        with col1:
            st.write(f"**{key}**")

        with col2:
            st.write(value)

    custom_divider()

    st.markdown("### Tahapan pengolahan citra untuk klasifikasi")

    methods = [
        "Preprocessing citra grayscale",
        "Resize citra menjadi 256 × 256 piksel",
        "Normalisasi intensitas citra",
        "Segmentasi menggunakan otsu thresholding dan operasi morfologi",
        "Ekstraksi First-Order Statistical Features (12 fitur)",
        "Ekstraksi Gray-Level Co-occurrence Matrix / GLCM (6 fitur)",
        "Ekstraksi Local Binary Pattern / LBP (10 fitur)",
        "Ekstraksi Shape Features (6 fitur)",
        "Standardisasi fitur menggunakan StandardScaler",
        "Klasifikasi menggunakan SVM Linear Balanced"
    ]

    for i, method in enumerate(methods, start=1):

        st.write(f"{i}. {method}")

    custom_divider()

    st.markdown("### Kategori kelas dari klasifikasi")

    col1, col2, col3 = st.columns(3)

    col1.success("Normal")
    col2.warning("Benign")
    col3.error("Malignant")

    custom_divider()

    st.markdown(
        "### data evaluasi model klasifikasi splitting data 80:20 (data uji 240 irisan data)"
        
        "data evaluasi model dengan splitting data 80:20 (71 Dataset pasien vs. 18 Dataset Pasien)",
               )

    col1, col2 = st.columns(2)

    col1.metric(
        "Akurasi tingkat citra",
        "90,83%"
    )

    col2.metric(
        "Akurasi tingkat pasien",
        "94,44%"
    )

    st.caption(
        """
        Pembagian data pasien 80:20.
        Jumlah data uji adalah 240 citra dan 18 pasien.
        """
    )

    custom_divider()


# ============================================================
# 8. FOOTER
# ============================================================

custom_divider()

st.caption(
    "LungCT Classifier | Project Based - Klasifikasi Citra CT Paru"
)
