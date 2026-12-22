"""AgroEdge Streamlit demo: offline screening, scouting log, and scenario calculator."""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from agroedge.economics import Scenario, calculate
from agroedge.inference import load_checkpoint, predict_image

st.set_page_config(page_title="AgroEdge", page_icon="🌱", layout="wide")
st.title("🌱 AgroEdge")
st.caption("Offline leaf-condition screening and scouting planner — research prototype")
st.warning(
    "Research prototype only. Model output is a preliminary screening signal, not a confirmed "
    "plant diagnosis. Do not choose or apply pesticides based on this app. Follow product labels, "
    "local regulations, and qualified agronomic advice."
)

ART = Path("artifacts")
MODEL_OPTIONS = {
    "MobileNetV3-Small": ART / "mobilenet_v3_small" / "best.pt",
    "ResNet18": ART / "resnet18" / "best.pt",
    "EfficientNet-B0": ART / "efficientnet_b0" / "best.pt",
}


@st.cache_resource(show_spinner="Loading the local model…")
def get_model(path, modified):
    return load_checkpoint(path)


tab1, tab2, tab3 = st.tabs(["Leaf screening", "Scouting log", "Economic scenario"])

with tab1:
    st.subheader("Image screening")
    selected_name = st.selectbox("Local model checkpoint", list(MODEL_OPTIONS))
    model_path = MODEL_OPTIONS[selected_name]
    source = st.radio("Image source", ["Upload image", "Camera"], horizontal=True)
    uploaded = (
        st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
        if source == "Upload image" else st.camera_input("Take a leaf photo")
    )
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Input image", width=360)
            if model_path.is_file():
                try:
                    model, classes = get_model(str(model_path), model_path.stat().st_mtime)
                    results = predict_image(model, classes, image, top_k=3)
                    st.subheader("Model output — requires human review")
                    for item in results:
                        st.write(f"**{item['label']}** — score: {item['score']:.3f}")
                    st.caption(
                        "Scores are softmax outputs, not calibrated confidence or proof of disease. "
                        "Performance on local varieties, lighting, and backgrounds may differ from "
                        "the training dataset."
                    )
                    st.info("Have a qualified person verify the plant condition before taking any action.")
                except Exception as exc:
                    st.error(f"Could not load or run the checkpoint: {exc}")
            else:
                st.info(f"No trained {selected_name} checkpoint is installed. Run the training pipeline first.")
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
    else:
        st.write("Provide a leaf photo to begin. Record lighting, camera, crop, and plot code when collecting research images.")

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
        log_path = Path("scouting_log.csv")
        if log_path.exists():
            row = pd.concat([pd.read_csv(log_path), row], ignore_index=True)
        row.to_csv(log_path, index=False)
        st.success("Record saved locally to scouting_log.csv.")
    log_path = Path("scouting_log.csv")
    if log_path.exists():
        df = pd.read_csv(log_path)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download scouting CSV", df.to_csv(index=False).encode(), "scouting_log.csv", "text/csv")

with tab3:
    st.subheader("Transparent treatment-area scenario")
    st.caption("Enter locally verified costs. The calculation is a scenario, not a treatment recommendation or evidence of savings.")
    with st.form("economic_scenario"):
        area = st.number_input("Total block area (hectares)", min_value=0.01, value=1.0, step=0.1)
        blanket = st.slider("Fraction treated in baseline scenario (%)", 0, 100, 100)
        treated = st.slider("Fraction treated in hypothetical targeted scenario (%)", 0, 100, 10)
        cost = st.number_input("Treatment cost per hectare (MDL)", min_value=0.0, value=0.0, step=100.0)
        scouting = st.number_input("Additional scouting cost (MDL)", min_value=0.0, value=0.0, step=50.0)
        other = st.number_input("Other incremental costs (MDL)", min_value=0.0, value=0.0, step=50.0)
        submitted_scenario = st.form_submit_button("Calculate scenario")
    if submitted_scenario:
        result = calculate(Scenario(
            area_ha=area, blanket_fraction=blanket / 100,
            treated_fraction=treated / 100, cost_per_ha=cost,
            scouting_cost=scouting, other_cost=other
        ))
        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline cost", f"{result['baseline_cost']:,.2f} MDL")
        c2.metric("Hypothetical targeted cost + scouting", f"{result['targeted_treatment_cost'] + result['incremental_cost']:,.2f} MDL")
        c3.metric("Net scenario difference", f"{result['net_saving']:,.2f} MDL")
        st.write(f"Net scenario difference as % of baseline: {result['saving_percent'] if result['saving_percent'] is not None else 'N/A'}")
        st.write(f"Scenario ROI: {result['roi_percent'] if result['roi_percent'] is not None else 'N/A'}")
        st.json(result)
        st.warning(
            "All values are user-entered assumptions. This is not a measured economic result, "
            "does not prove that treatment can safely be restricted, and must not guide pesticide use. "
            "Obtain agronomist advice and retain dated local quotations or invoices."
        )
