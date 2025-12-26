import streamlit as st
import joblib
import neattext.functions as nfx
import numpy as np
import pandas as pd
from googletrans import Translator

# Load the model pipeline
@st.cache_resource
def load_model_pipeline():
    return joblib.load("emotion_detection_xgb_pipeline.pkl")

# Mapping of integer labels to emotions (assuming alphabetical order from LabelEncoder)
# Based on the dataset analysis in the notebook: anger, disgust, fear, joy, neutral, sadness, shame, surprise
# However, label encoder typically sorts unique values alphabetically.
EMOTION_LABELS = {
    0: "anger",
    1: "disgust",
    2: "fear",
    3: "joy",
    4: "neutral",
    5: "sadness",
    6: "shame",
    7: "surprise"
}

def main():
    st.title("Emotion Detection App")
    st.subheader("Detect Emotions from Text")

    with st.form("emotion_form"):
        raw_text = st.text_area("Type Here")
        submit_text = st.form_submit_button(label='Submit')

    if submit_text:
        col1, col2 = st.columns(2)
        
        translator = Translator()
        
        # Translation logic
        if raw_text:
             detection = translator.detect(raw_text)
             if detection.lang != 'en':
                 translated_text = translator.translate(raw_text, dest='en').text
                 st.info(f"Translated from {detection.lang}: {translated_text}")
                 process_text = translated_text
             else:
                 process_text = raw_text
        else:
            process_text = ""


        # Preprocessing
        clean_text = nfx.remove_userhandles(process_text)
        clean_text = nfx.remove_stopwords(clean_text)

        with col1:
            st.success("Original Text")
            st.write(raw_text)

            st.success("Prediction")
            
            pipeline = load_model_pipeline()
            # Predict
            prediction = pipeline.predict([clean_text])[0]
            probability = pipeline.predict_proba([clean_text])
            
            # Get max probability
            confidence = np.max(probability)

            st.write(f"{EMOTION_LABELS.get(prediction, 'Unknown')}: {confidence:.2f}")
            st.info(f"Confidence: {confidence*100:.2f}%")

        with col2:
            st.success("Prediction Probability")
            # Create a DataFrame for the probabilities
            proba_df = pd.DataFrame(probability, columns=EMOTION_LABELS.values())
            st.bar_chart(proba_df.T)

if __name__ == '__main__':
    main()
