import streamlit as st
import requests
from PIL import Image

st.set_page_config(
    page_title="LeafCare | Crop Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #f5f8f1 0%, #edf5ed 100%); color: #193528; }
.block-container { max-width: 1150px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #173d2b; }
[data-testid="stSidebar"] * { color: #f4fff5 !important; }
.hero { background: linear-gradient(120deg, #174a32, #2f7950); padding: 2rem 2.2rem; border-radius: 24px; color: white; margin-bottom: 1.5rem; box-shadow: 0 12px 30px #153d2b20; }
.hero h1 { color: white; font-size: 2.4rem; margin: 0 0 .4rem 0; }
.hero p { color: #e1f4e5; font-size: 1.05rem; margin: 0; }
.panel { background: white; padding: 1.4rem; border-radius: 20px; border: 1px solid #e1ebe1; box-shadow: 0 8px 25px #244a3010; }
.muted { color: #607568; font-size: .92rem; }
div.stButton > button { background: #267448; color: white; border: 0; border-radius: 12px; padding: .65rem 1.1rem; font-weight: 700; }
div.stButton > button:hover { background: #1b5c37; color: white; border: 0; }
div[data-testid="stFileUploader"] { background: #f8fbf7; border: 1px dashed #9dbda5; border-radius: 14px; padding: 1rem; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌿 LeafCare")
    st.caption("SMART FARMING • SIMPLE INSIGHTS")
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("1. Upload a tomato leaf photo\\n2. Send it to the prediction API\\n3. Review the model result")
    st.markdown("---")
    st.markdown("**Supported classes**")
    st.markdown("- Early blight\\n- Late blight\\n- Healthy")
    st.markdown("---")
    st.caption("Student project prototype • Not a substitute for expert agricultural advice")

st.markdown("""
<div class="hero">
  <h1>🍃 Crop Disease Detector</h1>
  <p>Upload a tomato leaf image and get an AI model prediction in seconds.</p>
</div>
""", unsafe_allow_html=True)

api_url = st.text_input(
    "Prediction API endpoint",
    value="http://127.0.0.1:8000/predict",
    help="Keep this address unless your API is running on a different host or port."
)

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("📤 Upload a leaf image")
    uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Your uploaded leaf", use_container_width=True)
    else:
        st.info("Choose a clear photo of a single tomato leaf to get started.")
    predict_clicked = st.button("🔍  Predict disease", use_container_width=True, disabled=uploaded is None)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("📊 Prediction result")
    if not uploaded:
        st.markdown("### Your result will appear here")
        st.markdown('<p class="muted">Upload an image, then click Predict disease.</p>', unsafe_allow_html=True)
    elif predict_clicked:
        try:
            response = requests.post(
                api_url.strip(),
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            prediction = result.get("prediction", "Unknown")
            confidence = float(result.get("confidence", 0))
            st.success("Prediction completed")
            st.markdown(f"### 🌱 {prediction.replace('_', ' ')}")
            st.progress(max(0.0, min(1.0, confidence)))
            st.metric("Model confidence", f"{confidence:.1%}")
            st.caption("Confidence is the model's score, not a guarantee of correctness.")
        except requests.exceptions.MissingSchema:
            st.error("The API URL is empty or invalid. Enter http://127.0.0.1:8000/predict")
        except requests.RequestException as exc:
            st.error("Could not reach the prediction API.")
            st.markdown("**Fix:** Start the API in another terminal using `uvicorn api:app --reload`.")
            st.code(str(exc))
        except (ValueError, KeyError) as exc:
            st.error(f"The API returned an unexpected result: {exc}")
    else:
        st.markdown("### Ready when you are")
        st.markdown('<p class="muted">Your prediction and confidence score will be shown here.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("")
st.caption("Built for learning with a small tomato-leaf image dataset. Predictions may be incorrect; consult an agricultural expert for important decisions.")
