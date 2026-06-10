import streamlit as st

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide"
)

import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image

import os

DATA_ROOT = "Plant_Disease_Dataset"
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR   = os.path.join(DATA_ROOT, "valid")
TEST_DIR  = os.path.join(DATA_ROOT, "test")


# ---------------- CONFIG ----------------
MODEL_PATH = "plant_disease_stage1_best_tf"   # SavedModel folder
IMG_SIZE = (224, 224)  # use your training size (224,224 or 128,128)

CUSTOM_CSS = """
<style>

html, body, .main {
    background-color: #f8fafc; /* Light clean background */
    color: #0f172a;
}

/* Card container */
.card {
    background: #ffffff;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1.2rem;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}

/* App Title */
.app-title {
    font-size: 2.3rem;
    font-weight: 800;
    color: #1e293b;
}

/* Subtitle text */
.app-subtitle {
    color: #475569;
    font-size: 1rem;
    margin-top: 8px;
}

/* Section heading */
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0f172a;
}

/* Label text */
.label-text {
    font-weight: 600;
    color: #334155;
    font-size: 0.9rem;
}

/* Severity badges */
.badge {
    display: inline-block;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}

.badge-healthy {
    background: #ccfbf1;
    color: #0f766e;
    border: 1px solid #99f6e4;
}

.badge-danger {
    background: #ffe4e6;
    color: #be123c;
    border: 1px solid #fecdd3;
}

/* Suggested list */
ul.suggestion-list {
    padding-left: 1.2rem;
    margin-top: 0.4rem;
}

ul.suggestion-list li {
    margin-bottom: 0.2rem;
    font-size: 0.92rem;
    color: #334155;
}

/* Footer note */
.info-note {
    font-size: 0.75rem;
    color: #64748b;
}
</style>
"""


# class_names: SAME ORDER as training (train_ds.class_names)
class_names = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Rice___Neck_Blast",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Sugarcane_Bacterial Blight",
    "Sugarcane_Healthy",
    "Sugarcane_Red Rot",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
    "Wheat___Brown_Rust",
    "Wheat___Healthy",
    "Wheat___Yellow_Rust",
]

disease_info = {
    # ------------ APPLE ------------
    "Apple___Apple_scab": {
        "severity": "Moderate – can reduce yield and fruit quality",
        "summary": "Fungal disease causing dark, scabby lesions on leaves and fruits, especially in cool and wet conditions.",
        "management": [
            "Remove and destroy fallen leaves and infected fruits after harvest.",
            "Prune tree to improve air circulation and reduce leaf wetness duration.",
            "Use resistant or tolerant varieties where possible and follow local fungicide recommendations if disease is severe."
        ],
    },
    "Apple___Black_rot": {
        "severity": "Moderate to severe in humid areas",
        "summary": "Fungal disease causing leaf spots, fruit rot and cankers on branches.",
        "management": [
            "Prune and destroy infected branches and mummified fruits.",
            "Avoid wounding the tree and keep pruning tools sanitized.",
            "Follow local plant protection advice for fungicide use when pressure is high."
        ],
    },
    "Apple___Cedar_apple_rust": {
        "severity": "Usually moderate but can defoliate trees",
        "summary": "Rust fungus causing yellow-orange leaf spots and premature leaf drop, needs both apple and juniper hosts.",
        "management": [
            "Remove or reduce nearby juniper/cedar hosts if practical.",
            "Prune infected twigs and dispose away from orchard.",
            "Use resistant varieties and apply fungicides only as per local guidelines in high-risk areas."
        ],
    },
    "Apple___healthy": {
        "severity": "No disease detected",
        "summary": "Leaf appears healthy with no major disease symptoms.",
        "management": [
            "Maintain regular irrigation and balanced fertilization.",
            "Monitor plants regularly for early signs of disease.",
            "Keep orchard clean by removing fallen leaves and fruits."
        ],
    },

    # ------------ CHERRY ------------
    "Cherry_(including_sour)___Powdery_mildew": {
        "severity": "Mild to moderate but can reduce vigor",
        "summary": "White powdery fungal growth on leaves and shoots, common in warm, dry conditions.",
        "management": [
            "Prune dense canopy to improve air movement.",
            "Avoid excessive nitrogen fertilization which promotes soft, susceptible growth.",
            "Remove heavily infected shoots and follow local fungicide advice if disease is spreading fast."
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "severity": "No disease detected",
        "summary": "No visible disease; tree looks healthy.",
        "management": [
            "Continue good irrigation and nutrition practices.",
            "Monitor regularly, especially during humid or rainy periods.",
            "Maintain orchard hygiene and proper pruning."
        ],
    },

    # ------------ MAIZE / CORN ------------
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "severity": "Moderate to severe – can reduce yield",
        "summary": "Elongated gray to tan lesions on leaves caused by a fungus, often in warm and humid conditions.",
        "management": [
            "Use crop rotation and avoid continuous maize in the same field.",
            "Use resistant hybrids if available.",
            "Avoid excessive irrigation on foliage; consult local experts before using fungicides."
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "severity": "Usually mild to moderate",
        "summary": "Rust pustules on leaves caused by a fungal pathogen, more common in cool, moist weather.",
        "management": [
            "Use resistant varieties or hybrids when possible.",
            "Monitor fields regularly; severe infections may justify fungicide in commercial fields.",
            "Remove volunteer maize plants that can carry the disease."
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "severity": "Moderate to severe – yield loss possible",
        "summary": "Long gray-green to tan lesions on leaves, caused by a fungal pathogen.",
        "management": [
            "Rotate crops and avoid maize residues staying on soil surface.",
            "Use resistant hybrids suited for local conditions.",
            "Consider fungicide sprays in high-value crops if recommended by extension services."
        ],
    },
    "Corn_(maize)___healthy": {
        "severity": "No disease detected",
        "summary": "Leaves appear healthy with no major disease symptoms.",
        "management": [
            "Maintain balanced fertilization and proper plant spacing.",
            "Scout fields regularly for early disease signs.",
            "Manage weeds and crop residues to reduce future disease risk."
        ],
    },

    # ------------ GRAPE ------------
    "Grape___Black_rot": {
        "severity": "Moderate to severe – can damage bunches",
        "summary": "Fungal disease causing brown leaf spots and shriveled black fruits.",
        "management": [
            "Remove mummified berries and infected shoots from vines and ground.",
            "Train and prune vines to improve air flow and faster drying.",
            "Apply fungicides according to local schedules if disease pressure is high."
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "severity": "Chronic and potentially serious",
        "summary": "Complex disease causing leaf striping, berry spotting and trunk decay over time.",
        "management": [
            "Remove and destroy severely affected vines or arms.",
            "Avoid trunk injuries and protect pruning wounds.",
            "Consult local viticulture experts for long-term vineyard management strategies."
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "severity": "Mild to moderate",
        "summary": "Angular leaf spots that may cause defoliation in severe cases.",
        "management": [
            "Improve air circulation through careful pruning and training.",
            "Avoid overhead irrigation during late hours.",
            "Collect and destroy highly infected leaves after pruning."
        ],
    },
    "Grape___healthy": {
        "severity": "No disease detected",
        "summary": "Canopy looks clean and healthy.",
        "management": [
            "Maintain good pruning and training practices.",
            "Monitor regularly especially in wet seasons.",
            "Keep vineyard floor clean and manage weeds."
        ],
    },

    # ------------ PEACH ------------
    "Peach___Bacterial_spot": {
        "severity": "Moderate – fruit blemishes and leaf drop",
        "summary": "Small water-soaked spots on leaves and fruits caused by bacteria.",
        "management": [
            "Use resistant or tolerant cultivars when available.",
            "Avoid working in wet foliage to reduce spread.",
            "Remove heavily infected twigs and follow local guidance on copper or other bactericides."
        ],
    },
    "Peach___healthy": {
        "severity": "No disease detected",
        "summary": "Leaf and fruit look healthy.",
        "management": [
            "Maintain regular pruning and nutrient management.",
            "Inspect trees regularly for early disease or insect issues.",
            "Remove fallen leaves and fruits from under the tree."
        ],
    },

    # ------------ PEPPER (BELL) ------------
    "Pepper,_bell___Bacterial_spot": {
        "severity": "Moderate – can affect yield and fruit quality",
        "summary": "Dark, water-soaked spots on leaves and fruits caused by bacteria.",
        "management": [
            "Use certified clean seed and resistant varieties if available.",
            "Avoid overhead irrigation that splashes water between plants.",
            "Remove severely infected plants and follow local advice on bactericide sprays."
        ],
    },
    "Pepper,_bell___healthy": {
        "severity": "No disease detected",
        "summary": "Plant appears healthy.",
        "management": [
            "Maintain good spacing and avoid water logging.",
            "Scout crop regularly for early disease or insect attack.",
            "Rotate with non-solanaceous crops to reduce soil-borne problems."
        ],
    },

    # ------------ POTATO ------------
    "Potato___Early_blight": {
        "severity": "Moderate – can reduce yield and tuber size",
        "summary": "Concentric ring spots on older leaves caused by a fungal pathogen.",
        "management": [
            "Avoid stress by providing balanced nutrition and timely irrigation.",
            "Remove highly infected plant debris after harvest.",
            "Use recommended fungicides only as per local guidelines when disease is increasing."
        ],
    },
    "Potato___Late_blight": {
        "severity": "Severe – can destroy crop under cool, wet conditions",
        "summary": "Water-soaked lesions on leaves and stems with white growth under humid conditions.",
        "management": [
            "Use resistant varieties and avoid overhead irrigation during late hours.",
            "Destroy infected plant residues promptly.",
            "In commercial fields, follow strict local spray schedules for late blight management."
        ],
    },
    "Potato___healthy": {
        "severity": "No disease detected",
        "summary": "Foliage looks clean and vigorous.",
        "management": [
            "Maintain hilling and proper spacing.",
            "Monitor during rainy/cool periods for early signs of blight.",
            "Remove volunteer potato plants from previous crops."
        ],
    },

    # ------------ RICE ------------
    "Rice___Brown_Spot": {
        "severity": "Moderate – reduces grain quality and yield",
        "summary": "Brown spots on leaves and grains, often linked with nutrient stress and fungal infection.",
        "management": [
            "Ensure balanced fertilization, especially adequate nitrogen and potassium.",
            "Use certified seed and avoid too-deep sowing.",
            "Remove or plough in heavily infected straw after harvest."
        ],
    },
    "Rice___Healthy": {
        "severity": "No disease detected",
        "summary": "Rice leaves look healthy without major lesions.",
        "management": [
            "Maintain recommended fertilizer and water management schedule.",
            "Monitor regularly, especially at tillering and panicle initiation.",
            "Avoid excessive nitrogen that can favor many diseases."
        ],
    },
    "Rice___Leaf_Blast": {
        "severity": "Severe – major yield loss possible",
        "summary": "Spindle-shaped lesions with gray centers and brown margins caused by blast fungus.",
        "management": [
            "Use blast-resistant varieties where available.",
            "Avoid excessive nitrogen and dense planting.",
            "Maintain proper water level and follow local recommendations for fungicide sprays in high-risk stages."
        ],
    },
    "Rice___Neck_Blast": {
        "severity": "Very severe – can cause empty panicles",
        "summary": "Infection at the neck of the panicle leading to broken or empty panicles.",
        "management": [
            "Prefer resistant varieties and avoid late sowing in high-risk areas.",
            "Manage nitrogen levels carefully and avoid heavy doses at late stages.",
            "Follow local blast management schedules closely during panicle initiation to heading."
        ],
    },

    # ------------ STRAWBERRY ------------
    "Strawberry___Leaf_scorch": {
        "severity": "Mild to moderate – mainly affects foliage",
        "summary": "Small purple spots that may merge and scorch leaves.",
        "management": [
            "Remove old and infected leaves during renovation.",
            "Use drip irrigation instead of overhead watering.",
            "Ensure good spacing and air circulation between plants."
        ],
    },
    "Strawberry___healthy": {
        "severity": "No disease detected",
        "summary": "Foliage appears healthy and green.",
        "management": [
            "Maintain clean beds and mulch to reduce soil splash.",
            "Check regularly for leaf spots and fruit rots.",
            "Rotate fields and avoid planting strawberries repeatedly in same area."
        ],
    },

    # ------------ SUGARCANE ------------
    "Sugarcane_Bacterial Blight": {
        "severity": "Moderate to severe depending on variety",
        "summary": "Leaf blight with yellowing and drying caused by bacteria.",
        "management": [
            "Use healthy setts from disease-free seed plots.",
            "Remove and destroy severely affected clumps.",
            "Grow resistant varieties recommended by local agriculture department."
        ],
    },
    "Sugarcane_Healthy": {
        "severity": "No disease detected",
        "summary": "Cane foliage looks normal.",
        "management": [
            "Maintain recommended spacing and irrigation.",
            "Avoid water stagnation and excessive nitrogen.",
            "Monitor periodically for early signs of red rot or smut."
        ],
    },
    "Sugarcane_Red Rot": {
        "severity": "Serious – major yield loss and lodging",
        "summary": "Internal reddish discoloration of canes with sour smell, a major fungal disease.",
        "management": [
            "Immediately rogue out and destroy infected clumps.",
            "Use only disease-free seed cane from certified sources.",
            "Follow recommended resistant varieties and crop rotation; consult local experts for specific fungicide seed treatments."
        ],
    },

    # ------------ TOMATO ------------
    "Tomato___Bacterial_spot": {
        "severity": "Moderate – affects leaves and fruits",
        "summary": "Small dark spots on leaves and fruits caused by bacteria.",
        "management": [
            "Use certified seed and resistant varieties where available.",
            "Avoid overhead irrigation and working in wet foliage.",
            "Remove severely infected plants and follow local bactericide recommendations if needed."
        ],
    },
    "Tomato___Early_blight": {
        "severity": "Moderate – common foliar disease",
        "summary": "Target-like concentric spots on older leaves.",
        "management": [
            "Remove lower infected leaves and plant debris.",
            "Avoid stress by proper irrigation and nutrition.",
            "Mulch soil to reduce splash and consider fungicides as per local advice in severe cases."
        ],
    },
    "Tomato___Late_blight": {
        "severity": "Severe – can destroy crop in cool, wet weather",
        "summary": "Water-soaked lesions with white growth under humid conditions on leaves and stems.",
        "management": [
            "Use resistant varieties and avoid overhead irrigation in late evening.",
            "Remove infected plants quickly to reduce spread.",
            "Follow regional late blight spray schedule if growing commercially."
        ],
    },
    "Tomato___Leaf_Mold": {
        "severity": "Mild to moderate – mainly in humid greenhouses",
        "summary": "Yellow spots on upper leaf surface with olive-green mold underneath.",
        "management": [
            "Improve ventilation and reduce humidity in protected cultivation.",
            "Avoid wetting leaves during irrigation.",
            "Remove heavily infected leaves and maintain proper plant spacing."
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "severity": "Moderate – can defoliate plants",
        "summary": "Small circular spots with dark borders on leaves.",
        "management": [
            "Remove infected lower leaves and debris after harvest.",
            "Avoid overhead watering and crowding of plants.",
            "Rotate away from tomato and related crops for a few seasons."
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "severity": "Mild to moderate – reduces vigor",
        "summary": "Tiny mites causing stippling, bronzing and webbing on leaves.",
        "management": [
            "Hose down plants with water to reduce mite populations.",
            "Encourage natural predators and avoid unnecessary insecticides.",
            "In severe cases, use recommended miticides only as per local guidance."
        ],
    },
    "Tomato___Target_Spot": {
        "severity": "Moderate – affects leaves and fruits",
        "summary": "Circular spots with concentric rings, can cause defoliation and fruit spots.",
        "management": [
            "Remove and destroy infected leaves and fruits.",
            "Avoid overhead irrigation and provide good air circulation.",
            "Use recommended fungicides only if disease becomes severe in commercial crops."
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "severity": "Severe in young plants – stunting and yield loss",
        "summary": "Virus spread mainly by whiteflies, causing leaf curling and yellowing.",
        "management": [
            "Use virus-free seedlings and resistant varieties if available.",
            "Manage whitefly population using yellow sticky traps and recommended insecticides.",
            "Remove and destroy severely affected plants to reduce virus source."
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "severity": "Moderate – reduces vigor and yield",
        "summary": "Mosaic mottling and distortion of leaves caused by a contact-transmitted virus.",
        "management": [
            "Avoid smoking while handling plants and wash hands before working.",
            "Disinfect tools regularly.",
            "Remove infected plants and avoid saving seed from diseased crops."
        ],
    },
    "Tomato___healthy": {
        "severity": "No disease detected",
        "summary": "Tomato foliage appears healthy.",
        "management": [
            "Maintain staking/pruning and proper fertilization.",
            "Inspect plants regularly for early leaf spots or insect pests.",
            "Avoid water splash on leaves by using drip or careful irrigation."
        ],
    },

    # ------------ WHEAT ------------
    "Wheat___Brown_Rust": {
        "severity": "Moderate – can impact yield if severe",
        "summary": "Brown rust pustules on leaves and stems caused by a fungal pathogen.",
        "management": [
            "Use rust-resistant varieties recommended for the region.",
            "Sow at recommended time to escape peak disease period.",
            "Follow local guidelines for fungicide application in epidemic years."
        ],
    },
    "Wheat___Healthy": {
        "severity": "No disease detected",
        "summary": "Crop appears healthy.",
        "management": [
            "Maintain recommended sowing rate and fertilizer schedule.",
            "Monitor regularly at critical growth stages.",
            "Manage weeds and volunteer wheat plants that may host diseases."
        ],
    },
    "Wheat___Yellow_Rust": {
        "severity": "Serious – can cause heavy yield loss",
        "summary": "Yellow stripe-like pustules on leaves caused by stripe rust fungus.",
        "management": [
            "Grow yellow rust-resistant varieties for your agro-climatic zone.",
            "Scout fields frequently in cool, moist periods.",
            "In commercial production, apply fungicides based on local extension recommendations when disease is detected early."
        ],
    },
}


NUM_CLASSES = len(class_names)

# ---------------- LOAD MODEL (SavedModel) ----------------
@st.cache_resource
def load_model():
    saved = tf.saved_model.load(MODEL_PATH)
    infer = saved.signatures["serving_default"]
    return infer

infer = load_model()

# ---------------- PREDICTION FUNCTION ----------------
def predict_image(pil_img: Image.Image):
    # PIL -> resized numpy
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    img_arr = np.array(img).astype("float32")
    img_batch = np.expand_dims(img_arr, axis=0)  # (1, H, W, 3)

    # call SavedModel
    outputs = infer(tf.constant(img_batch))
    probs = list(outputs.values())[0].numpy()[0]  # (NUM_CLASSES,)

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    return pred_class, confidence, probs

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------- STREAMLIT UI ----------------

# ---------------- STREAMLIT UI ----------------

# ---------------- STREAMLIT UI ----------------

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ App Settings")
    st.write("This model works best when:")
    st.markdown(
        "- Leaf is in focus\n"
        "- Good lighting (natural daylight preferred)\n"
        "- Single leaf dominating the image\n"
    )
    st.markdown("---")
    st.markdown("### ℹ️ Model Info")
    st.write(f"**Total classes:** {NUM_CLASSES}")
    st.write("Backend: TensorFlow SavedModel")
    st.write("Interface: Streamlit")
    st.markdown("---")
    # 👇 yahan se page select hoga
    page = st.radio("🔀 View", ["Prediction", "Dataset Explorer"])

# ================== PAGE 1: PREDICTION ==================
if page == "Prediction":

    # Title card
    st.markdown(
        """
        <div class="card">
            <div class="app-title">Plant Disease Detector 🌿</div>
            <p class="app-subtitle">
                Upload a clear leaf image and get instant disease prediction, severity level, 
                and simple management suggestions. Powered by your trained deep learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.1, 1.3])

    # ----- LEFT: Upload -----
    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📷 Upload Leaf Image</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "",
            type=["jpg", "jpeg", "png"],
            key="main_uploader"
        )

        if uploaded_file is None:
            st.info("No image uploaded yet. Upload a clear leaf photo to start prediction.")
        else:
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.image(pil_image, caption="Uploaded Image", use_column_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ----- RIGHT: Prediction -----
    with col_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🧪 Prediction & Diagnosis</div>', unsafe_allow_html=True)

        if uploaded_file is None:
            st.write("Waiting for image...")
            st.markdown(
                "<span class='label-text'>Tip:</span> Try uploading leaves from different crops (tomato, potato, rice, wheat, etc.)",
                unsafe_allow_html=True,
            )
        else:
            if st.button("🔍 Run Prediction"):
                with st.spinner("Analyzing leaf and running model..."):
                    pred_class, confidence, probs = predict_image(pil_image)

                # Main prediction
                st.markdown(
                    f"**Predicted class:** `{pred_class}`  \n"
                    f"**Confidence:** `{confidence*100:.2f}%`"
                )

                # Disease info
                info = disease_info.get(pred_class)

                if info:
                    is_healthy = "healthy" in pred_class.lower()
                    badge_class = "badge-healthy" if is_healthy else "badge-danger"
                    badge_label = "Healthy" if is_healthy else "Disease detected"

                    st.markdown(
                        f"<br><span class='badge {badge_class}'>{badge_label}</span>",
                        unsafe_allow_html=True,
                    )

                    st.markdown("<br><span class='label-text'>Severity:</span>", unsafe_allow_html=True)
                    st.write(info["severity"])

                    st.markdown("<span class='label-text'>Summary:</span>", unsafe_allow_html=True)
                    st.write(info["summary"])

                    st.markdown("<span class='label-text'>Suggested actions:</span>", unsafe_allow_html=True)
                    st.markdown(
                        "<ul class='suggestion-list'>" +
                        "".join([f"<li>{s}</li>" for s in info["management"]]) +
                        "</ul>",
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        "<p class='info-note'>Note: This is general guidance. Always follow your local agricultural "
                        "extension / experts for chemical and region-specific advice.</p>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("No detailed management information added for this class yet.")

                # Probabilities
                probs_np = np.array(probs)
                with st.expander("📊 View model probabilities & alternatives", expanded=False):
                    top5_idx = probs_np.argsort()[-5:][::-1]
                    top5_classes = [class_names[i] for i in top5_idx]
                    top5_probs = probs_np[top5_idx]

                    st.markdown("<span class='label-text'>Top-5 predictions:</span>", unsafe_allow_html=True)
                    df_top5 = pd.DataFrame({
                        "Class": top5_classes,
                        "Probability": top5_probs
                    })
                    st.table(df_top5.style.format({"Probability": "{:.2%}"}))

                    st.markdown("<span class='label-text'>All class probabilities:</span>", unsafe_allow_html=True)
                    df_all = pd.DataFrame({
                        "Class": class_names,
                        "Probability": probs_np
                    }).sort_values("Probability", ascending=False)
                    st.bar_chart(df_all.set_index("Class")["Probability"])
            else:
                st.write("Click **Run Prediction** to analyze the uploaded leaf.")

        st.markdown("</div>", unsafe_allow_html=True)

# ================== PAGE 2: DATASET EXPLORER ==================
else:
    st.markdown(
        """
        <div class="card">
            <div class="section-title">📂 Plant_Disease_Dataset Explorer</div>
            <p class="app-subtitle">
                Browse the <code>Plant_Disease_Dataset</code> structure – train, validation and test folders,
                class names and image counts. You can also preview a few sample images from any class.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    split = st.selectbox("Select dataset split", ["train", "valid", "test"])

    if split == "train":
        split_dir = TRAIN_DIR
    elif split == "valid":
        split_dir = VAL_DIR
    else:
        split_dir = TEST_DIR

    if not os.path.isdir(split_dir):
        st.error(f"Directory not found: {split_dir}")
    else:
        class_folders = sorted(
            [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        )

        # Counts table
        data = []
        for cls in class_folders:
            cls_path = os.path.join(split_dir, cls)
            img_files = [
                f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            data.append({"Class": cls, "Images": len(img_files)})

        st.markdown("### 🗂 Class overview")
        df_counts = pd.DataFrame(data)
        st.dataframe(df_counts, use_container_width=True)

        # Preview
        st.markdown("### 👀 Preview images")
        cls_selected = st.selectbox("Choose a class to preview", class_folders)
        n_samples = st.slider("Number of images to show", 1, 12, 4)

        cls_dir = os.path.join(split_dir, cls_selected)
        img_files = [
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        img_files = img_files[:n_samples]

        cols = st.columns(min(4, n_samples))
        for i, fname in enumerate(img_files):
            img_path = os.path.join(cls_dir, fname)
            try:
                img = Image.open(img_path).convert("RGB")
                with cols[i % len(cols)]:
                    st.image(img, caption=fname, use_column_width=True)
            except Exception as e:
                st.write(f"Could not open {fname}: {e}")