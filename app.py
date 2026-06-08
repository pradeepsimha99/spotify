import streamlit as st
import pandas as pd
import pickle

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Spotify Genre Predictor",
    page_icon="🎵",
    layout="wide"
)

# --------------------------------------------------
# Load Models
# --------------------------------------------------

@st.cache_resource
def load_models():
    with open("spotify_genre_model_et.pkl", "rb") as f:
        et_model = pickle.load(f)

    with open("spotify_genre_model_small.pkl", "rb") as f:
        rf_small_model = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    return et_model, rf_small_model, encoder


et_model, rf_small_model, encoder = load_models()

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🎵 Spotify Genre Predictor")

st.markdown("""
### Machine Learning Genre Prediction

Predict Spotify song genres using audio features.

#### Models Included
- Extra Trees Classifier
- Random Forest (Optimized)

#### Dataset
- 113,999 Songs
- 114 Genres
- 15 Audio Features
""")

st.divider()

# --------------------------------------------------
# Model Information
# --------------------------------------------------

info_col1, info_col2 = st.columns(2)

with info_col1:
    st.info("""
    Extra Trees Model
    
    • Faster predictions
    
    • Smaller model size
    
    • Better for deployment
    """)

with info_col2:
    st.info("""
    Random Forest Small
    
    • Traditional ensemble model
    
    • Good benchmark model
    
    • Easy to explain
    """)

# --------------------------------------------------
# Input Features
# --------------------------------------------------

st.header("🎛 Song Features")

col1, col2 = st.columns(2)

with col1:

    popularity = st.slider(
        "Popularity",
        min_value=0,
        max_value=100,
        value=50
    )

    duration_ms = st.number_input(
        "Duration (milliseconds)",
        min_value=0,
        value=200000
    )

    explicit = st.selectbox(
        "Explicit Content",
        [False, True]
    )

    danceability = st.slider(
        "Danceability",
        0.0,
        1.0,
        0.5
    )

    energy = st.slider(
        "Energy",
        0.0,
        1.0,
        0.5
    )

    key = st.slider(
        "Key",
        0,
        11,
        5
    )

    loudness = st.slider(
        "Loudness",
        -60.0,
        5.0,
        -10.0
    )

    mode = st.selectbox(
        "Mode",
        [0, 1]
    )

with col2:

    speechiness = st.slider(
        "Speechiness",
        0.0,
        1.0,
        0.1
    )

    acousticness = st.slider(
        "Acousticness",
        0.0,
        1.0,
        0.5
    )

    instrumentalness = st.slider(
        "Instrumentalness",
        0.0,
        1.0,
        0.0
    )

    liveness = st.slider(
        "Liveness",
        0.0,
        1.0,
        0.1
    )

    valence = st.slider(
        "Valence",
        0.0,
        1.0,
        0.5
    )

    tempo = st.slider(
        "Tempo",
        0.0,
        250.0,
        120.0
    )

    time_signature = st.selectbox(
        "Time Signature",
        [3, 4, 5]
    )

# --------------------------------------------------
# Predict Button
# --------------------------------------------------

if st.button("🎵 Predict Genre"):

    input_data = pd.DataFrame(
        [[
            popularity,
            duration_ms,
            explicit,
            danceability,
            energy,
            key,
            loudness,
            mode,
            speechiness,
            acousticness,
            instrumentalness,
            liveness,
            valence,
            tempo,
            time_signature
        ]],
        columns=[
            'popularity',
            'duration_ms',
            'explicit',
            'danceability',
            'energy',
            'key',
            'loudness',
            'mode',
            'speechiness',
            'acousticness',
            'instrumentalness',
            'liveness',
            'valence',
            'tempo',
            'time_signature'
        ]
    )

    # Extra Trees Prediction
    et_prediction = et_model.predict(input_data)
    et_genre = encoder.inverse_transform(et_prediction)[0]

    # Random Forest Prediction
    rf_prediction = rf_small_model.predict(input_data)
    rf_genre = encoder.inverse_transform(rf_prediction)[0]

    st.success("Prediction Completed Successfully!")

    st.subheader("🎯 Model Comparison")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            label="Extra Trees Prediction",
            value=et_genre
        )

    with result_col2:
        st.metric(
            label="Random Forest Prediction",
            value=rf_genre
        )

    st.subheader("📊 Input Features")

    st.dataframe(
        input_data,
        use_container_width=True
    )

st.divider()

st.caption(
    "Built with Streamlit, Scikit-Learn, Pandas, NumPy, Extra Trees and Random Forest."
)