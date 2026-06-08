# 🎵 Spotify Genre Prediction System

A Machine Learning project that predicts the genre of a Spotify song using its audio features.

Built using:

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Random Forest
- Extra Trees Classifier

---

# 📌 Project Overview

Spotify provides several audio features for every song, such as:

- Danceability
- Energy
- Loudness
- Tempo
- Acousticness
- Valence
- Speechiness

This project uses these features to predict the genre of a song.

The application allows users to enter song characteristics and compare predictions from two machine learning models:

1. Extra Trees Classifier
2. Random Forest Classifier (Optimized)

---

# 📊 Dataset Information

Dataset Source:

Spotify Tracks Dataset (Kaggle)

Dataset Statistics:

| Metric | Value |
|----------|----------|
| Total Records | 114,000 |
| Genres | 114 |
| Features | 15 |
| Missing Values | 3 |
| Duplicate Rows | 0 |

After cleaning:

- Rows Remaining: 113,999
- Features Used: 15

---

# 🔍 Exploratory Data Analysis (EDA)

## Missing Values

Only 3 missing values were found:

- artists
- album_name
- track_name

These rows were removed.

---

## Duplicate Records

Duplicate check:

```python
df.duplicated().sum()
```

Result:

```text
0
```

No duplicate rows were found.

---

## Popularity Distribution

Observations:

- Most songs have low to medium popularity.
- Very few songs have popularity above 80.
- Distribution is right-skewed.

---

## Correlation Analysis

Important correlations discovered:

| Features | Correlation |
|-----------|------------|
| Energy ↔ Loudness | 0.76 |
| Energy ↔ Acousticness | -0.73 |
| Loudness ↔ Acousticness | -0.59 |
| Danceability ↔ Valence | 0.48 |

Insights:

- Energetic songs tend to be louder.
- Acoustic songs tend to be less energetic.
- Danceable songs often have higher valence.

---

# ⚙️ Feature Selection

Removed columns:

```text
Unnamed: 0
track_id
artists
album_name
track_name
```

Reason:

These columns do not contribute meaningful information for genre prediction.

---

# 🤖 Machine Learning Models

## Model 1: Random Forest Classifier

Parameters:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
```

Accuracy:

```text
32.87%
```

---

## Feature Importance

Top Features:

1. Popularity
2. Duration
3. Acousticness
4. Danceability
5. Speechiness
6. Valence
7. Tempo
8. Loudness
9. Energy
10. Liveness

---

## Model 2: Random Forest Without Popularity

Purpose:

To determine whether popularity contributes to genre prediction.

Accuracy:

```text
25.93%
```

Observation:

Removing popularity reduced accuracy significantly.

Conclusion:

Popularity contributes useful information to genre classification in this dataset.

---

## Model 3: Optimized Random Forest

Created for deployment purposes.

Goals:

- Reduce model size
- Faster inference
- GitHub-friendly deployment

---

## Model 4: Extra Trees Classifier

Purpose:

Deployment-friendly model.

Advantages:

- Faster predictions
- Smaller file size
- Lower memory usage
- Suitable for Streamlit deployment

---

# 🚀 Streamlit Application

The application allows users to:

- Input Spotify audio features
- Predict song genre
- Compare predictions from two models
- View selected feature values

---

## Application Features

### Input Features

- Popularity
- Duration
- Explicit
- Danceability
- Energy
- Key
- Loudness
- Mode
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo
- Time Signature

### Predictions

The application displays:

- Extra Trees Prediction
- Random Forest Prediction

for easy comparison.

---

# 📁 Project Structure

```text
SpotifyGenreProject/
│
├── app.py
├── spotify.csv
├── spotify_genre_model_et.pkl
├── spotify_genre_model_small.pkl
├── label_encoder.pkl
├── requirements.txt
├── README.md
└── spotify_genre_project.ipynb
```

---

# 🛠 Installation

Clone the repository:

```bash
git clone <repository-url>
```

Move into project directory:

```bash
cd SpotifyGenreProject
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

---

# 📦 Requirements

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
```

---

# 🎯 Results

| Model | Accuracy |
|---------|---------|
| Random Forest | 32.87% |
| Random Forest (No Popularity) | 25.93% |
| Extra Trees | Deployment Model |

Key Finding:

Popularity was one of the most influential features for genre prediction.

---

# 🔮 Future Improvements

Possible enhancements:

- Hyperparameter tuning
- XGBoost implementation
- LightGBM implementation
- Deep Learning model
- Spotify API integration
- Song recommendation system
- Confidence score visualization
- Model explainability using SHAP

---

# 📚 Learning Outcomes

Through this project:

- Performed Exploratory Data Analysis
- Handled missing values
- Conducted feature selection
- Trained classification models
- Evaluated model performance
- Compared multiple models
- Reduced model size for deployment
- Built a Streamlit web application
- Prepared a machine learning project for GitHub

---

# 👨‍💻 Author

Built as a Machine Learning and Data Science portfolio project using Spotify audio feature data.