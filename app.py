import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="AutoValue | Car Price Prediction",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #17243b, #142c48);
    border: 1px solid #263b56;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 30px;
}

.eyebrow {
    color: #38bdf8;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero h1 {
    color: white;
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 800;
    margin: 0 0 12px;
}

.hero p {
    color: #b7c6d9;
    font-size: 15px;
    line-height: 1.7;
    margin: 0;
}

.section-title {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 800;
    margin: 8px 0 5px;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 20px;
}

.form-heading {
    color: #e2e8f0;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 16px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #0c1728 !important;
    border: 1px solid #34445c !important;
    border-radius: 10px !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] * {
    color: white !important;
}

div.stButton > button {
    width: 100%;
    min-height: 52px;
    background: linear-gradient(100deg, #0ea5e9, #2563eb);
    color: white;
    font-size: 15px;
    font-weight: 800;
    border: none;
    border-radius: 12px;
}

div.stButton > button:hover {
    color: white;
    border: none;
    background: linear-gradient(100deg, #0284c7, #1d4ed8);
}

.result-card {
    background: linear-gradient(120deg, #123b3b, #17364a);
    border: 1px solid #238b83;
    border-radius: 20px;
    padding: 27px 30px;
    margin-top: 24px;
}

.result-label {
    color: #99f6e4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-price {
    color: white;
    font-size: clamp(34px, 5vw, 48px);
    font-weight: 800;
    margin: 10px 0;
}

.result-note {
    color: #a7c9ca;
    font-size: 12px;
}

div[data-testid="stMetric"] {
    background: #121d30;
    border: 1px solid #26384f;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

div[data-testid="stMetricValue"] {
    color: white !important;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    line-height: 1.8;
    padding-top: 32px;
}
</style>
""")

@st.cache_resource
def load_model_assets():
    model = joblib.load("best_rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, scaler, model_columns

try:
    model, scaler, model_columns = load_model_assets()
except Exception as e:
    st.error("Unable to load the prediction model.")
    st.exception(e)
    st.stop()

st.html("""
<div class="hero">
    <div class="eyebrow">INTELLIGENT AUTOMOTIVE VALUATION</div>
    <h1>Discover Your Car's Value.</h1>
    <p>
        Get an estimated selling price for your vehicle using
        Machine Learning. Enter your car details and let the
        prediction model do the work.
    </p>
</div>
""")

st.html("""
<div class="section-title">🚘 Vehicle Information</div>
<div class="section-subtitle">
    Enter the details of your vehicle below.
</div>
""")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.html('<div class="form-heading">Vehicle specifications</div>')

    year = st.number_input(
        "Manufacturing Year",
        min_value=2000,
        max_value=2024,
        value=2020,
        step=1
    )

    km_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=1000000,
        value=30000,
        step=1000
    )

    transmission = st.selectbox(
        "Transmission Type",
        ["Manual", "Automatic"]
    )

with col2:
    st.html('<div class="form-heading">Ownership & fuel details</div>')

    owner = st.selectbox(
        "Ownership",
        [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above"
        ]
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "Electric", "LPG"]
    )

    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Trustmark Dealer"]
    )

st.markdown("---")

predict_button = st.button(
    "✦  PREDICT SELLING PRICE",
    use_container_width=True,
    type="primary"
)

if predict_button:
    try:
        input_data = pd.DataFrame({
            "year": [year],
            "km_driven": [km_driven],
            "transmission": [transmission],
            "owner": [owner],
            "fuel_type": [fuel_type],
            "seller_type": [seller_type]
        })

        input_data_encoded = pd.get_dummies(input_data)

        input_data_encoded = input_data_encoded.reindex(
            columns=model_columns,
            fill_value=0
        )

        input_data_scaled = scaler.transform(input_data_encoded)

        prediction = model.predict(input_data_scaled)

        predicted_price = float(prediction[0])

        if predicted_price < 0:
            st.warning("The model returned a negative estimate. Please check your model and training data.")

        else:
            st.html(f"""
            <div class="result-card">
                <div class="result-label">
                    YOUR ESTIMATED SELLING PRICE
                </div>
                <div class="result-price">
                    ₹ {predicted_price:,.2f} Lakh
                </div>
                <div class="result-note">
                    Machine-learning estimate based on your vehicle details.
                </div>
            </div>
            """)

            st.html("""
            <div class="section-title">Your Vehicle Summary</div>
            """)

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Manufacturing Year", str(year))
                st.metric("Fuel Type", fuel_type)

            with c2:
                st.metric("Kilometers Driven", f"{km_driven:,} km")
                st.metric("Transmission", transmission)

            with c3:
                st.metric("Ownership", owner)
                st.metric("Seller Type", seller_type)

            st.info(
                "Note: This is a machine-learning estimate. Actual selling prices "
                "may vary depending on vehicle condition, location and market demand."
            )

    except Exception as e:
        st.error("Prediction could not be generated.")
        st.exception(e)

st.html("""
<div class="footer">
    <strong>AUTO VALUE | CAR PRICE PREDICTION</strong><br>
    Powered by Random Forest Regression<br>
    Machine Learning Project
</div>
""")
