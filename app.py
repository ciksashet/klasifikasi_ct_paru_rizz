
import streamlit as st
from PIL import Image
from io import BytesIO

from inference_module import load_model, classify_uploaded_image

#latar belakang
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
        background-color: rgba(0, 0, 0, 0);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 320'%3E%3Cpath fill='%230284C7' fill-opacity='0.12' d='M0,96L48,112C96,128,192,160,288,160C384,160,480,128,576,112C672,96,768,96,864,117.3C960,139,1056,181,1152,186.7C1248,192,1344,160,1392,144L1440,128L1440,0L1392,0C1344,0,1248,0,1152,0C1056,0,960,0,864,0C768,0,672,0,576,0C480,0,384,0,288,0C192,0,96,0,48,0L0,0Z'%3E%3C/path%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: top;
        background-size: 100% auto;
    }

    [data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0);
    }
    </style>
""", unsafe_allow_html=True)
# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="LungCT Classifier by Rizal",
    page_icon="🫁",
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
        '<hr style="border: none; height: 2px; background: linear-gradient(90deg, #0284C7, transparent); margin: 1.5rem 0;">',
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

st.title("🫁 LungCT Classifier - Tugas Besar")

st.caption(
    "Mata Kuliah Simulasi & Pemodelan Fisika")
          
custom_divider()


# ============================================================
# 4. SIDEBAR NAVIGASI
# ============================================================
with st.sidebar:
    st.markdown("## LungCT")
    st.caption("Sistem Klasifikasi Citra CT Paru")
    st.divider()

    # Mengganti st.radio dengan tombol kapsul modern
    menu = st.segmented_control(
        "Menu Navigasi",
        ["Dashboard", "Klasifikasi CT", "Informasi Model"],
        default="Dashboard",
        selection_mode="single",
        width="stretch"
    )
    # Jaga-jaga jika pengguna mengklik ulang tombol aktif sehingga nilainya None
    if menu is None:
        menu = "Dashboard"

    st.divider()

    # Membungkus keterangan model dalam kotak berbingkai rapi
    with st.container(border=True):
        st.markdown("**Spesifikasi Sistem**")
        st.caption("📌 Project Based - Tugas Besar")
        st.caption("📌 Model: SVM Linear")
        st.caption("📌 Class Weight: Balanced")

# ============================================================
# 5. DASHBOARD
# ============================================================

if menu == "Dashboard":

    st.subheader("Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algoritma",
        "SVM Linear"
    )

    col2.metric(
        "Jumlah Kelas",
        "3"
    )

    col3.metric(
        "Tingkat Noise",
        "0%"
    )

    custom_divider()

    st.markdown("### Tentang Aplikasi")

    st.write(
        """
        LungCT Classifier merupakan aplikasi prototipe
        penelitian yang dikembangkan untuk melakukan
        klasifikasi citra CT paru ke dalam tiga kategori,
        yaitu Normal, Benign, dan Malignant.

        Sistem menggunakan tahapan preprocessing citra,
        segmentasi paru, ekstraksi fitur citra, dan
        klasifikasi menggunakan algoritma
        Support Vector Machine (SVM) Linear.
        """
    )

    st.markdown("### Alur Pengolahan Citra")

    steps = [
        "Upload citra CT paru",
        "Preprocessing citra (grayscale, resize, normalisasi)",
        "Segmentasi paru",
        "Ekstraksi 34 fitur citra",
        "Klasifikasi menggunakan SVM Linear Balanced",
        "Menampilkan hasil klasifikasi"
    ]

    for i, step in enumerate(steps, start=1):
        st.write(f"**{i}.** {step}")

    custom_divider()

    st.info(
        """
        Aplikasi ini merupakan prototipe penelitian
        untuk keperluan pembelajaran dan pengembangan
        metode klasifikasi citra medis.

        Hasil klasifikasi tidak dapat digunakan sebagai
        diagnosis medis atau pengganti pemeriksaan
        oleh tenaga medis profesional.
        """
    )


# ============================================================
# 6. KLASIFIKASI CITRA CT
# ============================================================

elif menu == "Klasifikasi CT":

    st.subheader("Klasifikasi Citra CT Paru")

    st.write(
        "Unggah citra CT paru untuk dilakukan "
        "preprocessing, segmentasi, ekstraksi fitur, "
        "dan klasifikasi menggunakan model SVM."
    )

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

            st.markdown("#### Citra Input")

            st.image(
                image,
                caption="Citra CT paru yang diunggah",
                use_container_width=True
            )

        with col2:

            st.markdown("#### Informasi Citra")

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
            "🔍 Proses Citra",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Sedang memproses citra CT..."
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
                    "Proses klasifikasi berhasil diselesaikan."
                )

                custom_divider()

                # ----------------------------------------
                # HASIL KLASIFIKASI
                # ----------------------------------------

                st.markdown("### Hasil Klasifikasi")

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
                    "Hasil ini merupakan keluaran model "
                    "klasifikasi eksperimental, bukan diagnosis medis."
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

                    st.image(
                        result["lung_mask"],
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
                    segmentasi, kesesuaian fitur, serta file
                    model yang digunakan.
                    """
                )

    else:

        st.info(
            "Silakan unggah citra CT paru terlebih dahulu."
        )


# ============================================================
# 7. INFORMASI MODEL
# ============================================================

elif menu == "Informasi Model":

    st.subheader("Informasi Model Klasifikasi")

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
        "Algoritma": "Support Vector Machine",
        "Kernel": "Linear",
        "Strategi Multikelas": "One-vs-One",
        "Parameter C": "1.0",
        "Class Weight": "Balanced",
        "Jumlah Fitur": "34",
        "Data Pelatihan": "Noise 0%",
        "Jumlah Kelas": "3"
    }

    for key, value in model_information.items():

        col1, col2 = st.columns([1, 2])

        with col1:
            st.write(f"**{key}**")

        with col2:
            st.write(value)

    custom_divider()

    st.markdown("### Tahapan Pengolahan Citra")

    methods = [
        "Preprocessing citra grayscale",
        "Resize citra menjadi 256 × 256 piksel",
        "Normalisasi intensitas citra",
        "Segmentasi menggunakan thresholding dan operasi morfologi",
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

    st.markdown("### Kategori Klasifikasi")

    col1, col2, col3 = st.columns(3)

    col1.success("Normal")
    col2.warning("Benign")
    col3.error("Malignant")

    custom_divider()

    st.markdown("### Evaluasi Model")

    col1, col2 = st.columns(2)

    col1.metric(
        "Akurasi Tingkat Citra",
        "90,83%"
    )

    col2.metric(
        "Akurasi Tingkat Pasien",
        "94,44%"
    )

    st.caption(
        """
        Nilai evaluasi tersebut merupakan hasil pengujian
        pada pembagian data pasien 80:20 dengan random state 42.
        Jumlah data uji adalah 240 citra dan 18 pasien.
        """
    )

    custom_divider()

    st.warning(
        """
        Model ini masih merupakan prototipe penelitian.
        Evaluasi dilakukan pada dataset yang digunakan
        dalam proyek dan belum membuktikan performa
        pada data klinis eksternal.
        """
    )


# ============================================================
# 8. FOOTER
# ============================================================

custom_divider()

st.caption(
    "LungCT Classifier | Project Based - Klasifikasi Citra CT Paru"
)
