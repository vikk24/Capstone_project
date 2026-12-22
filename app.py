from pathlib import Path

app_code = r'''import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AutoValue | Car Price Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(37, 99, 235, 0.13), transparent 28%),
        #0b1120;
    color: #eef2ff;
}
.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(120deg, #17243b 0%, #111c30 55%, #162d4b 100%);
    border: 1px solid rgba(148, 163, 184, .18);
    border-radius: 24px;
    padding: 34px 38px;
    margin-bottom: 26px;
    position: relative;
    overflow: hidden;
}
.hero:after {
    content: "AUTO";
    position: absolute;
    right: 25px;
    bottom: -36px;
    font-family: 'Manrope', sans-serif;
    font-size: 118px;
    font-weight: 800;
    letter-spacing: 8px;
    color: rgba(255,255,255,.035);
    pointer-events: none;
}
.eyebrow {
    color: #7dd3fc;
    text-transform: uppercase;
    letter-spacing: 2.2px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 10px;
}
.hero h1 {
    font-family: 'Manrope', sans-serif;
    color: #f8fafc;
    font-size: clamp(30px, 4vw, 43px);
    line-height: 1.15;
    margin: 0 0 10px 0;
    font-weight: 800;
}
.hero p {
    color: #b8c5d8;
    font-size: 15px;
    margin: 0;
    max-width: 620px;
}
.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 750;
    color: #f1f5f9;
    margin: 8px 0 5px 0;
}
.section-sub {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 18px;
}
.panel {
    background: #121d30;
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 20px;
    padding: 23px 25px 15px 25px;
    margin-bottom: 18px;
}
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #0c1627 !important;
    border: 1px solid #2b3b54 !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}
div[data-baseweb="input"] input {
    color: #f8fafc !important;
}
div[data-baseweb="select"] * {
    color: #f8fafc !important;
}
div.stButton > button {
    width: 100%;
    border: 0;
    border-radius: 12px;
    padding: 14px 18px;
    background: linear-gradient(100deg, #38bdf8, #2563eb);
    color: white;
    font-size: 15px;
    font-weight: 750;
    min-height: 50px;
    transition: all .2s ease;
}
div.stButton > button:hover {
    border: 0;
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(37, 99, 235, .25);
    color: white;
}
.result-card {
    background: linear-gradient(125deg, #123b3b, #142d3d 70%, #172b46);
    border: 1px solid rgba(45, 212, 191, .3);
    border-radius: 20px;
    padding: 25px 28px;
    margin-top: 22px;
}
.result-label {
    color: #99f6e4;
    text-transform: uppercase;
    letter-spacing: 1.7px;
    font-size: 11px;
    font-weight: 700;
}
.result-price {
    color: #f0fdfa;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(34px, 5vw, 48px);
    font-weight: 800;
    margin: 7px 0 4px 0;
}
.result-note {
    color: #a7c9ca;
    font-size: 12px;
}
.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding-top: 25px;
}
div[data-testid="stAlert"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load model assets
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    model = joblib.load("best_rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, scaler, model_columns

try:
    model, scaler, model_columns = load_assets()
except Exception as exc:
    st.error("The prediction model could not be loaded. Please check that all model files are present and compatible.")
    st.exception(exc)
    st.stop()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="eyebrow">Intelligent vehicle valuation</div>
    <h1>Find your car's value.</h1>
    <p>Enter a few details about your vehicle and get an estimated selling price powered by a machine learning model.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Vehicle inputs
# ---------------------------------------------------------
st.markdown('<div class="section-heading">Vehicle details</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Tell us about the car you want to value.</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="panel">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        year = st.number_input(
            "Manufacturing year",
            min_value=2000,
            max_value=2024,
            value=2020,
            step=1,
            help="Select the year the car was manufactured."
        )
        transmission = st.selectbox(
            "Transmission",
            options=["Manual", "Automatic"]
        )

    with col2:
        km_driven = st.number_input(
            "Kilometres driven",
            min_value=0,
            max_value=1_000_000,
            value=30_000,
            step=1_000,
            help="Enter the total distance covered by the car."
        )
        owner = st.selectbox(
            "Previous ownership",
            options=[
                "First Owner",
                "Second Owner",
                "Third Owner",
                "Fourth & Above"
            ]
        )

    with col3:
        fuel_type = st.selectbox(
            "Fuel type",
            options=["Petrol", "Diesel", "Electric", "LPG"]
        )
        seller_type = st.selectbox(
            "Seller type",
            options=["Individual", "Trustmark Dealer"]
        )

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
st.markdown("<div style='height:5px'></div>", unsafe_allow_html=True)
predict = st.button("✦  Estimate selling price", type="primary")

if predict:
    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven],
        "transmission": [transmission],
        "owner": [owner],
        "fuel_type": [fuel_type],
        "seller_type": [seller_type],
    })

    # Preserve the original training feature alignment.
    input_data_encoded = pd.get_dummies(input_data)
    input_data_encoded = input_data_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    try:
        input_data_scaled = scaler.transform(input_data_encoded)
        prediction = model.predict(input_data_scaled)
        predicted_price = float(prediction[0])

        if predicted_price < 0:
            st.warning("The model returned a negative estimate. Please check the input or model training data.")
        else:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Estimated selling price</div>
                <div class="result-price">₹ {predicted_price:,.2f} Lakh</div>
                <div class="result-note">Model-generated estimate · Actual market price may vary</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-heading">Your vehicle summary</div>', unsafe_allow_html=True)

            summary_cols = st.columns(3)
            summary = [
                ("Manufacturing year", str(year)),
                ("Distance driven", f"{km_driven:,} km"),
                ("Transmission", transmission),
                ("Fuel type", fuel_type),
                ("Ownership", owner),
                ("Seller type", seller_type),
            ]
            for index, (label, value) in enumerate(summary):
                with summary_cols[index % 3]:
                    st.metric(label=label, value=value)

            st.caption("This estimate is for informational purposes only and is not a guaranteed sale price.")

    except Exception as exc:
        st.error("Unable to generate a prediction for these inputs.")
        st.exception(exc)

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("""
<div class="footer">
    AUTO VALUE &nbsp;·&nbsp; Machine Learning Car Price Estimator
</div>
""", unsafe_allow_html=True)
'''

out = Path("/mnt/data/app.py")
out.write_text(app_code, encoding="utf-8")
print(f"Created {out} ({out.stat().st_size:,} bytes)")
