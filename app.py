```python
import streamlit as st
import pandas as pd
import joblib

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AutoValue | Car Price Prediction",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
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
    max-width: 1150px;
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
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #a9bbd1;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    font-size: 21px;
    font-weight: 800;
    color: #f8fafc;
    margin: 15px 0 5px;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 20px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #111d30 !important;
    border: 1px solid #34445c !important;
    border-radius: 10px !important;
}

div[data-baseweb="input"] input {
    color: white !important;
}

div[data-baseweb="select"] * {
    color: white !important;
}

div.stButton > button {
    width: 100%;
    height: 52px;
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
    padding: 28px;
    margin-top: 25px;
}

.result-label {
    color: #99f6e4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-price {
    color: white;
    font-size: 44px;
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
    padding-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load("best_rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    model_columns = joblib.load("model_columns.pkl")

    return model, scaler, model_columns


try:

    model, scaler, model_columns = load_model()

except Exception as e:

    st.error("Unable to load the prediction model.")

    st.code(str(e))

    st.stop()


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <div class="eyebrow">
        INTELLIGENT AUTOMOTIVE VALUATION
    </div>

    <h1>Discover Your Car's Value.</h1>

    <p>
        Get an estimated selling price for your vehicle
        using Machine Learning. Enter your car details
        and let our prediction model do the work.
    </p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# VEHICLE INPUT SECTION
# =====================================================

st.markdown(
    '<div class="section-title">🚘 Vehicle Information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">Enter the details of your vehicle below.</div>',
    unsafe_allow_html=True
)


col1, col2 = st.columns(2, gap="large")


with col1:

    st.markdown("#### Vehicle specifications")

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

    st.markdown("#### Ownership & fuel details")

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


# =====================================================
# PREDICTION BUTTON
# =====================================================

st.markdown("---")

predict_button = st.button(
    "✦  PREDICT SELLING PRICE",
    use_container_width=True
)


# =====================================================
# PREDICTION LOGIC
# =====================================================

if predict_button:

    try:

        # Prepare input data
        input_data = pd.DataFrame({

            "year": [year],

            "km_driven": [km_driven],

            "transmission": [transmission],

            "owner": [owner],

            "fuel_type": [fuel_type],

            "seller_type": [seller_type]

        })


        # One-hot encoding
        input_data_encoded = pd.get_dummies(input_data)


        # Match training columns
        input_data_encoded = input_data_encoded.reindex(
            columns=model_columns,
            fill_value=0
        )


        # Apply scaler
        input_data_scaled = scaler.transform(
            input_data_encoded
        )


        # Predict price
        prediction = model.predict(
            input_data_scaled
        )

        predicted_price = float(prediction[0])


        # Display result
        if predicted_price < 0:

            st.warning(
                "The model returned a negative price. "
                "Please check your model and training data."
            )

        else:

            st.markdown(f"""
            <div class="result-card">

                <div class="result-label">
                    YOUR ESTIMATED SELLING PRICE
                </div>

                <div class="result-price">
                    ₹ {predicted_price:,.2f} Lakh
                </div>

                <div class="result-note">
                    AI-powered estimate based on your vehicle details.
                </div>

            </div>
            """, unsafe_allow_html=True)


            # Vehicle summary
            st.markdown(
                '<div class="section-title">Your Vehicle Summary</div>',
                unsafe_allow_html=True
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Manufacturing Year", year)
                st.metric("Fuel Type", fuel_type)

            with c2:
                st.metric("Kilometers Driven", f"{km_driven:,} km")
                st.metric("Transmission", transmission)

            with c3:
                st.metric("Ownership", owner)
                st.metric("Seller Type", seller_type)


            st.info(
                "Note: This is a machine learning estimate. "
                "Actual selling prices may vary depending on "
                "vehicle condition, location and market demand."
            )


    except Exception as e:

        st.error("Prediction could not be generated.")

        st.code(str(e))


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">

    AUTO VALUE | CAR PRICE PREDICTION

    <br><br>

    Powered by Random Forest Regression
    &nbsp; • &nbsp;
    Machine Learning Project

</div>
""", unsafe_allow_html=True)
```
