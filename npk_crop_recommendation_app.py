import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="NPK Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the pre-trained model
@st.cache_data
def load_model():
    try:
        # Resolve model path relative to this script file to avoid cwd issues
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(script_dir, 'models', 'npk_crop_model.pkl')

        # Also allow a fallback to parent-folder 'models' (if script moved)
        candidate_parent = os.path.normpath(os.path.join(script_dir, '..', 'models', 'npk_crop_model.pkl'))

        tried = [candidate, candidate_parent]
        model_data = None
        for p in tried:
            if os.path.exists(p):
                model_data = joblib.load(p)
                st.success(f"Loaded model from: {p}")
                return model_data

        # If not found, raise to be caught below
        raise FileNotFoundError(f"Model file not found. Tried: {tried}")
    except FileNotFoundError:
        st.error("Model file not found. Please ensure the model is trained and saved in a 'models' folder next to this script.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load the model data
model_data = load_model()

# Crop requirements for reference
crop_requirements = {
    'Rice': {'N': (80, 120), 'P': (40, 60), 'K': (40, 60)},
    'Wheat': {'N': (100, 140), 'P': (50, 70), 'K': (50, 70)},
    'Corn': {'N': (120, 180), 'P': (60, 90), 'K': (60, 100)},
    'Barley': {'N': (60, 100), 'P': (30, 50), 'K': (40, 60)},
    'Soybean': {'N': (40, 80), 'P': (40, 80), 'K': (80, 120)},
    'Cotton': {'N': (100, 150), 'P': (50, 80), 'K': (80, 120)},
    'Sugarcane': {'N': (150, 200), 'P': (60, 100), 'K': (100, 150)},
    'Tomato': {'N': (120, 160), 'P': (80, 120), 'K': (150, 200)},
    'Potato': {'N': (100, 140), 'P': (60, 100), 'K': (120, 180)},
    'Onion': {'N': (80, 120), 'P': (50, 80), 'K': (100, 140)}
}

# Streamlit app
def main():
    # Header
    st.title("🌾 NPK Crop Recommendation System")
    st.markdown("### Get intelligent crop recommendations based on soil NPK analysis")
    st.markdown("---")
    
    if model_data is None:
        return

    # Mode selection: either predict crop from NPK or recommend additions for a target crop
    mode = st.selectbox("Select mode:", ["Predict crop from NPK", "Recommend additions for a crop"])

    # Create layout columns
    col1, col2 = st.columns([1, 1])

    if mode == "Predict crop from NPK":
        with col1:
            st.subheader("📊 Soil NPK Input")
            # Create input form
            with st.form("npk_form"):
                st.markdown("**Enter your soil's NPK values:**")
                nitrogen = st.number_input("Nitrogen (N) - mg/kg", value=100.0, min_value=0.0, max_value=300.0, step=1.0, help="Typical range: 40-200 mg/kg")
                phosphorus = st.number_input("Phosphorus (P) - mg/kg", value=50.0, min_value=0.0, max_value=200.0, step=1.0, help="Typical range: 20-120 mg/kg")
                potassium = st.number_input("Potassium (K) - mg/kg", value=80.0, min_value=0.0, max_value=250.0, step=1.0, help="Typical range: 40-200 mg/kg")
                submit_button = st.form_submit_button("🔍 Get Crop Recommendation", use_container_width=True)

            st.markdown("**Current NPK Values:**")
            npk_data = {
                'Nutrient': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)'],
                'Value (mg/kg)': [nitrogen, phosphorus, potassium],
                'Status': [get_nutrient_status(nitrogen, 'N'), get_nutrient_status(phosphorus, 'P'), get_nutrient_status(potassium, 'K')]
            }
            st.dataframe(pd.DataFrame(npk_data), use_container_width=True)

        with col2:
            st.subheader("🌱 Prediction Results")
            if submit_button:
                # Validate inputs
                if nitrogen <= 0 or phosphorus <= 0 or potassium <= 0:
                    st.error("Please enter positive values for all NPK nutrients.")
                else:
                    with st.spinner("Analyzing soil and generating recommendation..."):
                        predicted_crop, probabilities = predict_crop(nitrogen, phosphorus, potassium, model_data)

                    st.success(f"🏆 **Recommended Crop: {predicted_crop}**")
                    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
                    st.markdown("**Top 3 Recommendations:**")
                    for i, (crop, prob) in enumerate(sorted_probs):
                        confidence = prob * 100
                        medal = "🥇" if i == 0 else ("🥈" if i == 1 else "🥉")
                        st.markdown(f"{medal} **{crop}**: {confidence:.1f}% confidence")

                    create_probability_chart(probabilities)
                    show_crop_comparison(nitrogen, phosphorus, potassium, predicted_crop)
            else:
                st.info("👆 Enter your soil NPK values and click 'Get Crop Recommendation' to see results.")

    else:
        # Recommend additions for a selected crop
        with col1:
            st.subheader("🧾 Target Crop + Current Soil")
            # Quick crop-only lookup: show optimal ranges and midpoint without needing current soil
            with st.expander("🔎 Crop requirements lookup (no soil input needed)"):
                lookup_crop = st.selectbox("Choose crop to view requirements:", options=list(crop_requirements.keys()), key="lookup_crop")
                if st.button("Show crop requirements", key="show_reqs"):
                    req = crop_requirements.get(lookup_crop)
                    if req:
                        mid_n = (req['N'][0] + req['N'][1]) / 2
                        mid_p = (req['P'][0] + req['P'][1]) / 2
                        mid_k = (req['K'][0] + req['K'][1]) / 2
                        df_req = pd.DataFrame({
                            'Nutrient': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)'],
                            'Optimal Min': [req['N'][0], req['P'][0], req['K'][0]],
                            'Optimal Max': [req['N'][1], req['P'][1], req['K'][1]],
                            'Midpoint (target)': [round(mid_n,2), round(mid_p,2), round(mid_k,2)]
                        })
                        st.dataframe(df_req, use_container_width=True)
                    else:
                        st.error('Crop requirements not found')
            with st.form("additions_form"):
                st.markdown("**Select a target crop and enter your current NPK values:**")
                target_crop = st.selectbox("Target crop:", options=model_data.get('target_names', []), key="target_crop")
                cur_n = st.number_input("Current Nitrogen (N) - mg/kg", value=100.0, min_value=0.0, max_value=1000.0, step=1.0, key="cur_n")
                cur_p = st.number_input("Current Phosphorus (P) - mg/kg", value=50.0, min_value=0.0, max_value=1000.0, step=1.0, key="cur_p")
                cur_k = st.number_input("Current Potassium (K) - mg/kg", value=80.0, min_value=0.0, max_value=1000.0, step=1.0, key="cur_k")
                method = st.radio("Target strategy:", options=["Midpoint of optimal range (recommended)", "Minimum optimal level"], key="method")
                submit_add = st.form_submit_button("✅ Recommend Additions", use_container_width=True)

            st.markdown("**Your current NPK:**")
            st.dataframe(pd.DataFrame({'Nutrient': ['N', 'P', 'K'], 'Value (mg/kg)': [cur_n, cur_p, cur_k]}))

        with col2:
            st.subheader("🧪 Additions Recommendation")
            if submit_add:
                if target_crop not in crop_requirements:
                    st.error(f"Unknown crop: {target_crop}")
                else:
                    strategy = 'mid' if method.startswith('Mid') else 'min'
                    additions, target_vals = recommend_additions(cur_n, cur_p, cur_k, target_crop, strategy)

                    st.markdown(f"### Target crop: **{target_crop}**")
                    table = pd.DataFrame({
                        'Nutrient': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)'],
                        'Current': [cur_n, cur_p, cur_k],
                        'Target': [target_vals['N'], target_vals['P'], target_vals['K']],
                        'Add (mg/kg)': [additions['N'], additions['P'], additions['K']]
                    })
                    st.dataframe(table, use_container_width=True)

                    st.markdown("**Practical notes:**")
                    st.markdown("- Values are approximate mg/kg adjustments to bring soil to the selected target. Actual fertilizer rates depend on soil bulk density, depth and fertilizer formulation.")
                    st.markdown("- When in doubt, consult a local agronomist before applying large amounts.")
    
    # Additional information section
    st.markdown("---")
    create_info_section()

def get_nutrient_status(value, nutrient):
    """Get status of nutrient level"""
    ranges = {
        'N': {'low': 60, 'high': 150},
        'P': {'low': 30, 'high': 90},
        'K': {'low': 50, 'high': 120}
    }
    
    if value < ranges[nutrient]['low']:
        return "🔴 Low"
    elif value > ranges[nutrient]['high']:
        return "🟡 High"
    else:
        return "🟢 Optimal"

def create_probability_chart(probabilities):
    """Create a bar chart for crop probabilities"""
    # Convert to percentage and sort
    prob_df = pd.DataFrame(list(probabilities.items()), columns=['Crop', 'Probability'])
    prob_df['Probability'] = prob_df['Probability'] * 100
    prob_df = prob_df.sort_values('Probability', ascending=True)
    
    # Create horizontal bar chart
    fig = px.bar(
        prob_df, 
        x='Probability', 
        y='Crop',
        orientation='h',
        title="Crop Recommendation Probabilities (%)",
        color='Probability',
        color_continuous_scale='Viridis'
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis_title="Confidence (%)",
        yaxis_title="Crop Type"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_crop_comparison(n, p, k, recommended_crop):
    """Show comparison with ideal crop requirements"""
    st.markdown("**Soil vs Recommended Crop Requirements:**")
    
    if recommended_crop in crop_requirements:
        req = crop_requirements[recommended_crop]
        
        comparison_data = {
            'Nutrient': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)'],
            'Your Soil': [n, p, k],
            'Optimal Min': [req['N'][0], req['P'][0], req['K'][0]],
            'Optimal Max': [req['N'][1], req['P'][1], req['K'][1]],
            'Status': [
                get_crop_match_status(n, req['N']),
                get_crop_match_status(p, req['P']),
                get_crop_match_status(k, req['K'])
            ]
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)

def get_crop_match_status(value, optimal_range):
    """Check if value is within optimal range for crop"""
    min_val, max_val = optimal_range
    if min_val <= value <= max_val:
        return "✅ Perfect Match"
    elif value < min_val:
        return "⬇️ Below Optimal"
    else:
        return "⬆️ Above Optimal"

def create_info_section():
    """Create informational section about NPK"""
    st.subheader("📚 About NPK Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🔵 Nitrogen (N)**
        - Essential for leaf growth
        - Promotes green foliage
        - Key for protein synthesis
        - Typical range: 40-200 mg/kg
        """)
    
    with col2:
        st.markdown("""
        **🟠 Phosphorus (P)**
        - Important for root development
        - Aids in flower/fruit formation
        - Energy transfer in plants
        - Typical range: 20-120 mg/kg
        """)
    
    with col3:
        st.markdown("""
        **🟡 Potassium (K)**
        - Regulates water uptake
        - Disease resistance
        - Fruit quality improvement
        - Typical range: 40-200 mg/kg
        """)
    
    # Model information
    if model_data:
        st.markdown("---")
        st.subheader("🤖 Model Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **Model Details:**
            - Algorithm: Random Forest Classifier
            - Accuracy: {model_data.get('accuracy', 'N/A'):.2%}
            - Features: {', '.join(model_data.get('feature_names', []))}
            """)
        
        with col2:
            st.markdown(f"""
            **Supported Crops:**
            {', '.join(model_data.get('target_names', []))}
            """)


def recommend_additions(cur_n, cur_p, cur_k, target_crop, strategy='mid'):
    """Compute required additions (mg/kg) to reach target crop ranges.
    strategy: 'mid' to aim for midpoint, 'min' to aim for minimum optimal level.
    Returns (additions_dict, target_values_dict)
    """
    if target_crop not in crop_requirements:
        raise ValueError(f"Unknown crop: {target_crop}")

    req = crop_requirements[target_crop]

    if strategy == 'mid':
        target_n = (req['N'][0] + req['N'][1]) / 2
        target_p = (req['P'][0] + req['P'][1]) / 2
        target_k = (req['K'][0] + req['K'][1]) / 2
    else:
        target_n = req['N'][0]
        target_p = req['P'][0]
        target_k = req['K'][0]

    # Compute additions needed (only positive additions; negative means already above target)
    add_n = max(0.0, round(target_n - cur_n, 2))
    add_p = max(0.0, round(target_p - cur_p, 2))
    add_k = max(0.0, round(target_k - cur_k, 2))

    additions = {'N': add_n, 'P': add_p, 'K': add_k}
    target_vals = {'N': round(target_n, 2), 'P': round(target_p, 2), 'K': round(target_k, 2)}

    return additions, target_vals


# Function to predict crop for new NPK values
def predict_crop(n, p, k, model_data=None):
    # Prepare input
    input_data = np.array([[n, p, k]])
    
    # Scale input
    input_scaled = model_data['scaler'].transform(input_data)
    
    # Predict
    prediction = model_data['model'].predict(input_scaled)
    predicted_crop = model_data['label_encoder'].inverse_transform(prediction)[0]
    
    # Get prediction probabilities
    probabilities = model_data['model'].predict_proba(input_scaled)[0]
    
    # Create probability dictionary
    prob_dict = {crop: prob for crop, prob in zip(model_data['target_names'], probabilities)}

    return predicted_crop, prob_dict

if __name__ == '__main__':
    main()
