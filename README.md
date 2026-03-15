# Emotion Detection By Texts

## Objective
The objective of this project is to build a multilingual emotion detection system that can automatically identify the emotional state expressed in a text input.

The system supports input in multiple languages by translating the text into a common language (English) and then applying Natural Language Processing (NLP) and Machine Learning (ML) techniques to classify emotions such as joy, sadness, anger, fear, etc.

This project aims to demonstrate:
- Core NLP preprocessing techniques
- Feature extraction using TF-IDF
- Supervised machine learning for text classification
- Practical handling of multilingual text data

## Approach
The system follows a structured NLP pipeline as described below:

### 1. User Input
The system accepts text input from the user in any supported language.

### 2. Language Detection
The input language is automatically detected using a language identification module.

### 3. Translation
If the detected language is not English, the text is translated into English to maintain consistency in processing.

### 4. Text Preprocessing
The translated text is cleaned and normalized using NLP techniques such as:
- Lowercasing
- Tokenization
- Stopword removal
- Lemmatization

### 5. Feature Extraction (TF-IDF)
The preprocessed text is converted into numerical feature vectors using the Term Frequency–Inverse Document Frequency (TF-IDF) technique.

### 6. Model Training and Classification
A supervised machine learning classifier (e.g., Logistic Regression or SVM or RandomForest) is trained on an emotion-labeled dataset. The trained model predicts the emotion of the input text based on learned patterns.

### 7. Emotion Output
The final predicted emotion is displayed as the system output.

## Expected Output
The system should be able to automatically identify the emotional state expressed in a text input and display the predicted emotion as the system output.
It supports multilingual text by translating inputs into English before classification.

The model achieves reliable performance with measurable evaluation metrics such as:
- Accuracy
- Precision
- Recall
- F1-score

The system responds quickly and works efficiently on standard CPU-based systems without requiring specialized hardware.

The project successfully demonstrates a complete NLP-based emotion detection pipeline using traditional machine learning techniques.

Project Preview:
<img width="2086" height="1468" alt="Screenshot 2026-03-15 212340" src="https://github.com/user-attachments/assets/d0391afd-e4d5-434d-8b0f-ebda6640ee6e" />
<img width="1871" height="1506" alt="Screenshot 2026-03-15 213133" src="https://github.com/user-attachments/assets/ff513aa0-1583-4f98-b5bc-8448201b5ee7" />
<img width="1929" height="1481" alt="Screenshot 2026-03-15 213124" src="https://github.com/user-attachments/assets/263c1401-4241-4194-a212-2fccfb892175" />
<img width="1883" height="1470" alt="Screenshot 2026-03-15 212401" src="https://github.com/user-attachments/assets/0d13b688-f172-40e2-a0e1-65e9545b3d37" />

