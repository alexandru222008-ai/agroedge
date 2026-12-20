from pathlib import Path
import json
import io
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="AgroEdge", page_icon="🌱", layout="wide")
st.title("🌱 AgroEdge")
st.caption("Offline leaf-condition screening and scouting planner — research prototype")

ART = Path("artifacts")
model_path = ART / "mobilenet_v3_small" / "best.pt"
classes_path = ART / "mobilenet_v3_small" / "classes.json"

st.warning(
    "Research prototype only. A photo prediction is not a confirmed plant diagnosis. "
    "Do not select or apply pesticides based only on this app. Follow product labels, "
    "local regulations, and qualified agronomic advice."
)

tab1, tab2, tab3 = st.tabs(["Leaf screening", "Scouting log", "Economic scenario"])

with tab1:
    st.subheader("Image screening")
    up = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
    if up:
        image = Image.open(up).convert("RGB")
        st.image(image, caption="Uploaded image", width=360)
        if model_path.exists() and classes_path.exists():
            st.info("A model artifact was found. Run the command-line evaluation and verify its model card before using predictions in a study.")
            st.error("Prediction is intentionally disabled in this starter release until a validated inference artifact and model card are added.")
        else:
            st.info("No trained model is installed yet. This is expected before you run the training pipeline.")
    else:
        st.write("Upload a leaf photo to begin. For consistent experiments, use the same image conditions and record lighting, device, and plant/plot ID.")

with tab2:
    st.subheader("Field scouting record")
    with st.form("scouting"):
        col1, col2 = st.columns(2)
        with col1:
            date = st.date_input("Observation date")
            plot = st.text_input("Plot / tree code (avoid personal data)")
            crop = st.text_input("Crop type")
        with col2:
            observed = st.selectbox("Visual observation", ["No visible symptoms", "Possible symptoms", "Confirmed by expert"])
            notes = st.text_area("Notes")
        submitted = st.form_submit_button("Add record")
    if submitted:
        row = pd.DataFrame([{
            "date": str(date), "plot_code": plot, "crop": crop,
            "observation": observed, "notes": notes
        }])
        log = Path("scouting_log.csv")
        if log.exists():
            old = pd.read_csv(log)
            row = pd.concat([old, row], ignore_index=True)
        row.to_csv(log, index=False)
        st.success("Record saved locally to scouting_log.csv.")
    log = Path("scouting_log.csv")
    if log.exists():
        df = pd.read_csv(log)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download scouting CSV", df.to_csv(index=False).encode(), "scouting_log.csv", "text/csv")

with tab3:
    st.subheader("Transparent treatment-area scenario")
    st.caption("This calculator estimates a scenario only. It does not recommend pesticide dosage or treatment.")
    area = st.number_input("Total block area (hectares)", min_value=0.0, value=1.0, step=0.1)
    affected = st.slider("Observed affected fraction (%)", 0, 100, 10)
    blanket = st.slider("Fraction treated under blanket scenario (%)", 0, 100, 100)
    cost = st.number_input("Treatment cost per hectare (currency units)", min_value=0.0, value=0.0, step=10.0)
    observed_area = area * affected / 100
    blanket_area = area * blanket / 100
    targeted_cost = observed_area * cost
    blanket_cost = blanket_area * cost
    saving = max(0.0, blanket_cost - targeted_cost)
    c1, c2, c3 = st.columns(3)
    c1.metric("Observed affected area", f"{observed_area:.2f} ha")
    c2.metric("Scenario cost difference", f"{saving:.2f}")
    pct = (saving / blanket_cost * 100) if blanket_cost else 0
    c3.metric("Scenario reduction", f"{pct:.1f}%")
    st.caption("Assumes the entered affected fraction is correctly established and that treatment is appropriate. Real-world savings require field validation; this calculation is not evidence of efficacy.")
