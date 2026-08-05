# Emotion Detection from Text

A lightweight **multilingual emotion classifier**: type a message in many languages, and the app predicts emotions like joy, sadness, anger, fear, surprise, and more.

## What it does

1. Detect the input language  
2. Translate non-English text to English  
3. Clean text (user handles, stopwords via `neattext`)  
4. Run a trained **XGBoost** pipeline (`.pkl`)  
5. Show the predicted emotion + confidence and a probability chart  

UI is built with **Streamlit**.

## Emotions covered

`anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `shame`, `surprise`

## Stack

- Python 3.12+
- Streamlit
- scikit-learn style pipeline saved with `joblib`
- XGBoost (trained in `train.ipynb`)
- `googletrans` for language detect / translate
- `neattext` for cleaning

## Project layout

```
EmotionsBasedOnTexts/
├── app.py                              # Streamlit app
├── train.ipynb                         # training / experiments
├── emotion_detection_xgb_pipeline.pkl  # trained model bundle
├── pyproject.toml
└── README.md
```

## Setup

```bash
git clone https://github.com/ASWINN-M/EmotionsBasedOnTexts.git
cd EmotionsBasedOnTexts
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install streamlit joblib neattext numpy pandas googletrans==4.0.0-rc1 scikit-learn xgboost
```

## Run

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, type text, hit **Submit**.

## Training

Open `train.ipynb` to inspect data prep, feature extraction, and how `emotion_detection_xgb_pipeline.pkl` was produced. Retrain and overwrite the `.pkl` if you change the model.

## Portfolio

Featured on: [ASWINN-M/Portfolio](https://github.com/ASWINN-M/Portfolio)  
Live: https://ASWINN-M.github.io/Portfolio/

## Screenshots

See images embedded at the bottom of the previous project write-ups on GitHub (user-attachments), or run the app locally for a live demo.
