
import streamlit as st
import matlab.engine
from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime
import tempfile
import threading
import hashlib
import io
import zipfile

# ==========================================
# 1. Project Configuration
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MATLAB_DIR = PROJECT_DIR / "MATLAB_Code"
MODEL_PATH = PROJECT_DIR / "Models" / "Optimized_KNN_Model.mat"

st.set_page_config(
    page_title="Plant Health AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. Website Design
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #f4f8f4;
    color: #173b25;
}

[data-testid="stHeader"] {
    background: #f4f8f4;
}

[data-testid="stSidebar"] {
    background: #e2efe4;
    border-right: 1px solid #cbded0;
}

.stApp p,
.stApp li,
.stApp label {
    color: #244b32 !important;
}

h1, h2, h3, h4 {
    color: #205c38 !important;
}

[data-testid="stSidebar"] a {
    color: #176d38 !important;
}

[data-testid="stCaptionContainer"] p {
    color: #526b59 !important;
}

[data-testid="stMetric"] {
    background: #ffffff;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #d2e4d5;
    box-shadow: 0 4px 12px rgba(25,70,40,0.05);
}

[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricLabel"] * {
    color: #205c38 !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #ffffff;
    border: 2px dashed #83b591;
    border-radius: 15px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #205c38 !important;
}

[data-testid="stFileUploader"] small {
    color: #526b59 !important;
}

[data-testid="stFileUploaderFile"] * {
    color: #205c38 !important;
}

.stButton > button,
.stDownloadButton > button {
    background: #287a45 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button p,
.stDownloadButton > button p {
    color: white !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #195c32 !important;
}

[data-testid="stAlert"] {
    background: #e3efe6;
    border-radius: 12px;
}

[data-testid="stAlert"] * {
    color: #244b32 !important;
}

[data-testid="stProgress"] div[role="progressbar"] > div {
    background-color: #287a45;
}

[data-testid="stImage"] img {
    border-radius: 12px;
}

.hero {
    background: linear-gradient(
        120deg, #174b30, #40965b
    );
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin-bottom: 12px;
}

.hero p {
    color: #e5f5e8 !important;
    font-size: 17px;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    padding: 7px 15px;
    border-radius: 20px;
    font-size: 13px;
    margin-bottom: 15px;
}

.stage-title {
    min-height: 58px;
    font-size: 19px;
    font-weight: 650;
    color: #205c38;
    display: flex;
    align-items: center;
}

.result-card {
    padding: 25px;
    border-radius: 16px;
    margin: 15px 0;
    border: 1px solid #cbded0;
}

.result-card h2 {
    margin: 5px 0 10px 0;
}

.footer {
    text-align: center;
    color: #526b59;
    padding: 25px;
    font-size: 14px;
}

@media (max-width: 768px) {
    .hero {
        padding: 22px;
    }

    .hero h1 {
        font-size: 28px;
    }

    .stage-title {
        min-height: 35px;
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. MATLAB Connection
# ==========================================

@st.cache_resource
def start_matlab():

    engine = matlab.engine.start_matlab()

    engine.addpath(
        str(MATLAB_DIR),
        nargout=0
    )

    return engine, threading.Lock()


# ==========================================
# 4. Image Analysis Function
# ==========================================

def analyze_image(image):

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            "Optimized KNN model was not found."
        )

    engine, engine_lock = start_matlab()

    with tempfile.TemporaryDirectory() as temp:

        temp_dir = Path(temp)

        image_path = temp_dir / "uploaded.png"
        output_dir = temp_dir / "results"

        output_dir.mkdir()

        image.save(image_path)

        with engine_lock:

            predicted, vote, best_k, accuracy = (
                engine.Web_Disease_Detection(
                    str(image_path),
                    str(output_dir),
                    nargout=4
                )
            )

        result_images = {}

        for name in [
            "original",
            "preprocessed",
            "mask",
            "segmented",
            "boundary"
        ]:

            with Image.open(
                output_dir / f"{name}.png"
            ) as result_image:

                result_images[name] = (
                    result_image.copy()
                )

    return {
        "predicted": str(predicted).strip().title(),
        "vote": float(vote),
        "best_k": int(best_k),
        "accuracy": float(accuracy),
        "images": result_images,
        "date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }


# ==========================================
# 5. Downloadable Analysis Report
# ==========================================

def create_report(result, filename):

    report = f"""
PLANT LEAF DISEASE DETECTION
========================================

ANALYSIS REPORT

Analysis Date: {result['date']}
Image Name: {filename}

CLASSIFICATION RESULTS
----------------------------------------

Predicted Class: {result['predicted']}
KNN Vote Score: {result['vote']:.2f}%
Best K: {result['best_k']}
Model Test Accuracy: {result['accuracy']:.2f}%

MODEL INFORMATION
----------------------------------------

Classifier: Optimized KNN
Dataset: PlantVillage
Dataset Images: 4500
Training Images Before Augmentation: 3600
Testing Images: 900

IMAGE PROCESSING
----------------------------------------

1. Image Preprocessing
2. HSV Segmentation
3. Color Feature Extraction
4. GLCM Texture Feature Extraction
5. Shape Feature Extraction
6. Feature Normalization
7. Optimized KNN Classification

NOTE
----------------------------------------

The KNN vote score is not a guaranteed
probability of disease.

Model test accuracy refers to the original
held-out dataset evaluation, not the
accuracy of this individual prediction.

Predictions may be less reliable for
images outside the training dataset.

Computer Vision Course Project
Powered by MATLAB and Streamlit
"""

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        archive.writestr(
            "Analysis_Report.txt",
            report
        )

        for name, image in result["images"].items():

            image_buffer = io.BytesIO()

            image.save(
                image_buffer,
                format="PNG"
            )

            archive.writestr(
                f"{name}.png",
                image_buffer.getvalue()
            )

    return buffer.getvalue()


# ==========================================
# 6. Session State
# ==========================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "image_id" not in st.session_state:
    st.session_state.image_id = None


# ==========================================
# 7. Sidebar
# ==========================================

with st.sidebar:

    st.title("🌿 Plant Health AI")

    st.markdown("### About the Project")

    st.write(
        "Plant Leaf Disease Detection Using "
        "Image Segmentation and KNN Classification."
    )

    st.divider()

    st.markdown("### Technologies")

    st.markdown("""
    - MATLAB
    - Python
    - Streamlit
    - HSV Segmentation
    - GLCM Texture Features
    - Optimized KNN
    """)

    st.divider()

    st.markdown("### Supported Classes")

    st.markdown("""
    <div style="
        background:#d9efdf;
        color:#176d38;
        padding:14px;
        border-radius:10px;
        margin-bottom:10px;">
        Healthy
    </div>

    <div style="
        background:#fff0cf;
        color:#925900;
        padding:14px;
        border-radius:10px;
        margin-bottom:10px;">
        Early Blight
    </div>

    <div style="
        background:#fbe0e0;
        color:#a12626;
        padding:14px;
        border-radius:10px;
        margin-bottom:10px;">
        Late Blight
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Project Repository")

    st.markdown(
        "[View Project on GitHub]"
        "(https://github.com/TalaHadiCS/"
        "plant-leaf-disease-detection)"
    )

    st.caption("Computer Vision Course Project")


# ==========================================
# 8. Website Header
# ==========================================

st.html("""
<div class="hero">
    <div class="hero-tag">
        COMPUTER VISION • MACHINE LEARNING
    </div>

    <h1>🌿 Plant Leaf Disease Detection</h1>

    <p>
        Intelligent tomato leaf disease classification
        using image segmentation, feature extraction,
        and optimized KNN.
    </p>
</div>
""")
# ==========================================
# 9. Model Information
# ==========================================

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset Images", "4,500")
col2.metric("Test Accuracy", "83.67%")
col3.metric("Best K", "15")
col4.metric("Supported Classes", "3")

st.divider()


# ==========================================
# 10. Image Upload
# ==========================================

st.header("Upload a Leaf Image")

st.write(
    "Upload a tomato leaf image to analyze "
    "its condition and detect possible diseases."
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    current_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    if st.session_state.image_id != current_id:

        st.session_state.image_id = current_id

        st.session_state.analysis_result = None

    try:

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

    except Exception as error:

        st.error(f"Unable to read image: {error}")

        st.stop()

    left, right = st.columns([1, 2])

    with left:

        st.subheader("Uploaded Image")

        st.image(
            image,
            width="stretch"
        )

    with right:

        st.subheader("Image Information")

        st.write(
            f"**File Name:** {uploaded_file.name}"
        )

        st.write(
            f"**Width:** {image.width} pixels"
        )

        st.write(
            f"**Height:** {image.height} pixels"
        )

        st.write("**Color Mode:** RGB")
        st.write("**Processing Size:** 256 × 256")

        analyze = st.button(
            "🔍 Analyze Leaf",
            type="primary"
        )

    # ======================================
    # 11. Run Analysis
    # ======================================

    if analyze:

        st.session_state.analysis_result = None

        try:

            with st.spinner(
                "Processing image and detecting disease..."
            ):

                st.session_state.analysis_result = (
                    analyze_image(image)
                )

        except Exception as error:

            st.error(
                "An error occurred during image analysis."
            )

            st.code(str(error))

    # ======================================
    # 12. Classification Results
    # ======================================

    result = st.session_state.analysis_result

    if result is not None:

        predicted = result["predicted"]
        vote = result["vote"]
        best_k = result["best_k"]
        accuracy = result["accuracy"]

        st.divider()

        st.header("Classification Results")

        result_col, score_col, k_col, acc_col = (
            st.columns(4)
        )

        result_col.metric(
            "Predicted Class",
            predicted
        )

        score_col.metric(
            "KNN Vote Score",
            f"{vote:.2f}%"
        )

        k_col.metric(
            "Best K",
            best_k
        )

        acc_col.metric(
            "Model Test Accuracy",
            f"{accuracy:.2f}%"
        )

        if "healthy" in predicted.lower():

            background = "#dff3e4"
            color = "#176d38"
            message = (
                "The model predicts a healthy leaf."
            )
            symbol = "🌿"

        elif "early" in predicted.lower():

            background = "#fff0cf"
            color = "#925900"
            message = (
                "The model predicts Early Blight."
            )
            symbol = "⚠️"

        elif "late" in predicted.lower():

            background = "#fbe0e0"
            color = "#a12626"
            message = (
                "The model predicts Late Blight."
            )
            symbol = "⚠️"

        else:

            background = "#e3efe6"
            color = "#205c38"
            message = "Classification completed."
            symbol = "🔍"

        st.html(f"""
    
        <div class="result-card"
             style="background:{background};">

            <div style="
                color:{color};
                font-size:14px;
                font-weight:600;">
                CLASSIFICATION COMPLETED
            </div>

            <div style="
                color:{color};
                font-size:30px;
                font-weight:bold;
                margin:10px 0;">
                {symbol} {predicted}
            </div>

            <div style="color:{color};">
                {message}
            </div>

        </div>
        """)
        st.progress(
            max(0.0, min(vote / 100, 1.0)),
            text=f"KNN Vote Score: {vote:.2f}%"
        )

        # ==================================
        # 13. Processing Visualization
        # ==================================

        st.divider()

        st.header("Image Processing Pipeline")

        stages = [
            ("1. Original Image", "original"),
            ("2. Preprocessed Image", "preprocessed"),
            ("3. HSV Mask", "mask"),
            ("4. Segmented Leaf", "segmented"),
            ("5. Leaf Boundary", "boundary")
        ]

        row1 = st.columns(3)
        row2 = st.columns(3)

        stage_columns = [
            row1[0],
            row1[1],
            row1[2],
            row2[0],
            row2[1]
        ]

        for column, stage in zip(
            stage_columns,
            stages
        ):

            title, key = stage

            with column:

                st.markdown(
                    f'<div class="stage-title">'
                    f'{title}</div>',
                    unsafe_allow_html=True
                )

                st.image(
                    result["images"][key],
                    width="stretch"
                )

        with row2[2]:

            st.markdown(
                '<div class="stage-title">'
                '6. Final Prediction</div>',
                unsafe_allow_html=True
            )

            st.write(
                f"**Class:** {predicted}"
            )

            st.write(
                f"**Vote Score:** {vote:.2f}%"
            )

            st.write(
                "**Classifier:** Optimized KNN"
            )

            st.write(
                "**Features:** Color, Texture, Shape"
            )

            st.write(
                f"**Best K:** {best_k}"
            )

        st.caption(
            "The KNN vote score is not a guaranteed "
            "probability of disease. Predictions may "
            "be less reliable for images outside "
            "the training dataset."
        )

        # ==================================
        # 14. Download Analysis Results
        # ==================================

        st.divider()

        st.header("Download Analysis Results")

        st.write(
            "Download the classification report "
            "and all five image processing outputs."
        )

        report_data = create_report(
            result,
            uploaded_file.name
        )

        st.download_button(
            label="📥 Download Full Analysis (ZIP)",
            data=report_data,
            file_name="Plant_Leaf_Analysis.zip",
            mime="application/zip"
        )

else:

    st.session_state.analysis_result = None
    st.session_state.image_id = None

    st.info(
        "Please upload a tomato leaf image to begin."
    )


# ==========================================
# 15. Footer
# ==========================================

st.divider()

st.html("""
<div class="footer">
    <strong>Plant Health AI</strong>
    <br><br>
    Plant Leaf Disease Detection Using Image
    Segmentation and KNN Classification
    <br><br>
    Computer Vision Course Project
    <br>
    Powered by MATLAB and Streamlit
</div>
""")