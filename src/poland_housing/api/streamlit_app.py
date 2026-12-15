"""Streamlit frontend for Poland Housing Price Prediction."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from poland_housing.config import (
    BUILDING_TYPES,
    CONDITION_TYPES,
    OWNERSHIP_TYPES,
    POLISH_CITIES,
    get_settings,
)
from poland_housing.features.engineering import create_features
from poland_housing.models.predict import get_feature_importance, load_model

# Page config
st.set_page_config(
    page_title="Poland Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .stMetric {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_model():
    """Load the trained model (cached)."""
    settings = get_settings()
    try:
        return load_model(settings.model_path)
    except FileNotFoundError:
        return None


def main():
    # Header
    st.markdown(
        '<h1 class="main-header">🏠 Poland Housing Price Predictor</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p class="sub-header">Predict apartment prices in major Polish cities using machine learning</p>',
        unsafe_allow_html=True,
    )

    # Load model
    model = load_trained_model()

    if model is None:
        st.error("⚠️ Model not found. Please run `make train` to train the model first.")
        st.stop()

    # Sidebar - Input form
    st.sidebar.header("🏢 Apartment Details")

    # City selection with average price info
    city = st.sidebar.selectbox(
        "City",
        options=list(POLISH_CITIES.keys()),
        index=0,
        help="Select the city where the apartment is located",
    )

    city_info = POLISH_CITIES[city]
    st.sidebar.caption(f"Average price: ~{city_info['avg_price_sqm']:,} PLN/m²")

    # Building details
    st.sidebar.subheader("Building")

    building_type = st.sidebar.selectbox(
        "Building Type",
        options=BUILDING_TYPES,
        index=0,
    )

    col1, col2 = st.sidebar.columns(2)
    with col1:
        floor = st.number_input("Floor", min_value=0, max_value=50, value=3)
    with col2:
        floor_count = st.number_input("Total Floors", min_value=1, max_value=50, value=10)

    build_year = st.sidebar.slider(
        "Year Built",
        min_value=1920,
        max_value=2024,
        value=2015,
    )

    # Apartment details
    st.sidebar.subheader("Apartment")

    square_meters = st.sidebar.slider(
        "Size (m²)",
        min_value=15.0,
        max_value=200.0,
        value=55.0,
        step=1.0,
    )

    rooms = st.sidebar.slider(
        "Rooms",
        min_value=1,
        max_value=6,
        value=2,
    )

    # Location
    st.sidebar.subheader("Location")

    centre_distance = st.sidebar.slider(
        "Distance to City Centre (km)",
        min_value=0.0,
        max_value=25.0,
        value=5.0,
        step=0.5,
    )

    poi_count = st.sidebar.slider(
        "Points of Interest Nearby",
        min_value=0,
        max_value=30,
        value=10,
        help="Schools, restaurants, pharmacies, etc. within 500m",
    )

    # Condition and ownership
    st.sidebar.subheader("Condition & Ownership")

    condition = st.sidebar.selectbox(
        "Condition",
        options=CONDITION_TYPES,
        index=1,  # Default to "good"
    )

    ownership = st.sidebar.selectbox(
        "Ownership Type",
        options=OWNERSHIP_TYPES,
        index=1,  # Default to "full"
    )

    # Amenities
    st.sidebar.subheader("Amenities")

    has_parking = st.sidebar.checkbox("Parking Space", value=False)
    has_balcony = st.sidebar.checkbox("Balcony", value=True)
    has_elevator = st.sidebar.checkbox("Elevator", value=True)
    has_security = st.sidebar.checkbox("Security/Gated", value=False)
    has_storage = st.sidebar.checkbox("Storage Room", value=False)

    # Prepare input data
    input_data = {
        "city": city,
        "type": building_type,
        "squareMeters": square_meters,
        "rooms": rooms,
        "floor": floor,
        "floorCount": floor_count,
        "buildYear": build_year,
        "centreDistance": centre_distance,
        "poiCount": poi_count,
        "ownership": ownership,
        "condition": condition,
        "hasParkingSpace": has_parking,
        "hasBalcony": has_balcony,
        "hasElevator": has_elevator,
        "hasSecurity": has_security,
        "hasStorageRoom": has_storage,
        "schoolDistance": 0.5,
        "clinicDistance": 0.8,
        "postOfficeDistance": 0.4,
        "kindergartenDistance": 0.6,
        "restaurantDistance": 0.3,
        "collegeDistance": 1.5,
        "pharmacyDistance": 0.4,
    }

    # Create features and predict
    df = pd.DataFrame([input_data])
    df = create_features(df)

    prediction = model.predict(df)[0]
    price_per_m2 = prediction / square_meters

    # Main content area
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        # Prediction result
        st.markdown(
            f"""
        <div class="prediction-box">
            <h2 style="margin: 0; font-size: 1.2rem;">Estimated Price</h2>
            <h1 style="margin: 0.5rem 0; font-size: 3rem;">{prediction:,.0f} PLN</h1>
            <p style="margin: 0; opacity: 0.9;">{price_per_m2:,.0f} PLN/m²</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # Metrics row
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("City", city)

    with col2:
        st.metric("Size", f"{square_meters:.0f} m²")

    with col3:
        st.metric("Rooms", f"{rooms}")

    with col4:
        building_age = 2024 - build_year
        st.metric("Building Age", f"{building_age} years")

    # Comparison section
    st.markdown("---")
    st.subheader("📊 Price Comparison")

    col1, col2 = st.columns(2)

    with col1:
        # Compare with city average
        city_avg = city_info["avg_price_sqm"] * square_meters
        diff_percent = ((prediction - city_avg) / city_avg) * 100

        fig = go.Figure(
            go.Indicator(
                mode="number+delta",
                value=prediction,
                number={"prefix": "", "suffix": " PLN", "valueformat": ",.0f"},
                delta={
                    "reference": city_avg,
                    "valueformat": ",.0f",
                    "prefix": "",
                    "suffix": " PLN",
                },
                title={"text": f"vs {city} Average"},
            )
        )
        fig.update_layout(height=200, margin={"l": 20, "r": 20, "t": 50, "b": 20})
        st.plotly_chart(fig, use_container_width=True)

        if diff_percent > 0:
            st.info(f"This apartment is **{abs(diff_percent):.1f}% above** the city average")
        else:
            st.info(f"This apartment is **{abs(diff_percent):.1f}% below** the city average")

    with col2:
        # Price per m² by city
        city_prices = pd.DataFrame(
            [{"City": c, "Price/m²": info["avg_price_sqm"]} for c, info in POLISH_CITIES.items()]
        )
        city_prices = city_prices.sort_values("Price/m²", ascending=True)

        fig = px.bar(
            city_prices,
            x="Price/m²",
            y="City",
            orientation="h",
            title="Average Price per m² by City",
            color="Price/m²",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(
            height=400,
            showlegend=False,
            coloraxis_showscale=False,
        )

        # Highlight selected city
        fig.add_vline(
            x=price_per_m2,
            line_dash="dash",
            line_color="red",
            annotation_text="Your apartment",
        )

        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.markdown("---")
    st.subheader("🔍 What Affects the Price?")

    importance_df = get_feature_importance(model, top_n=10)

    if not importance_df.empty:
        fig = px.bar(
            importance_df.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 10 Most Important Features",
            color="importance",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            height=400,
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Importance",
            yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Input summary
    with st.expander("📋 Input Summary"):
        summary_df = pd.DataFrame(
            [
                {
                    "Parameter": k,
                    "Value": str(v),
                }
                for k, v in input_data.items()
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Footer
    st.markdown("---")
    st.markdown(
        """
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p><strong>⚠️ Disclaimer:</strong> Predictions are based on synthetic training data
        and should be used for educational and reference purposes only.</p>
        <p>Built with ❤️ by Eren Can Kilic |
        <a href="https://github.com/username/poland-housing-prices">GitHub</a></p>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
