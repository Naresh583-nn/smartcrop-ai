"""
SmartCrop AI - Smart Chat Intent Classification & KCC FAQ Retrieval Model
Trains Rasa-style TF-IDF + Logistic Regression intent classifier,
builds cosine similarity knowledge retrieval index on Kisan Call Centre (KCC) corpus,
and equips intent routing to specialized agricultural ML services.
"""

import os
import json
import joblib
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Extended Intent training examples
INTENT_TRAINING_DATA = [
    # disease_treatment
    ("How to treat tomato late blight?", "disease_treatment"),
    ("Tomato early blight symptoms and cure", "disease_treatment"),
    ("My potato leaves have dark brown blotches", "disease_treatment"),
    ("Late blight in potato treatment", "disease_treatment"),
    ("How to cure apple scab?", "disease_treatment"),
    ("Rice blast leaf treatment medicine", "disease_treatment"),
    ("Corn rust disease prevention spray", "disease_treatment"),
    ("Fungicide for leaf spots", "disease_treatment"),
    ("What spray for plant disease?", "disease_treatment"),

    # market_price
    ("What is the market price for onions?", "market_price"),
    ("Onion rate in Pune mandi today", "market_price"),
    ("Wheat price per quintal", "market_price"),
    ("What is the current mandi rate of wheat?", "market_price"),
    ("Tomato market price today", "market_price"),
    ("Mandi rates for cotton in Maharashtra", "market_price"),
    ("Rice paddy market rate", "market_price"),
    ("Where can I sell my crop for best price?", "market_price"),

    # crop_calendar
    ("When to plant rice in Punjab?", "crop_calendar"),
    ("Best time for sowing wheat", "crop_calendar"),
    ("Sowing season for cotton crop", "crop_calendar"),
    ("When should I plant maize?", "crop_calendar"),
    ("Optimal planting date for chickpea", "crop_calendar"),

    # fertilizer_advice
    ("Fertilizer dose for rice paddy", "fertilizer_advice"),
    ("What fertilizer is needed for wheat?", "fertilizer_advice"),
    ("How much urea per acre for sugarcane?", "fertilizer_advice"),
    ("NPK ratio for vegetable farming", "fertilizer_advice"),
    ("DAP application rate for crops", "fertilizer_advice"),

    # irrigation_advice
    ("How often should I water tomato crop?", "irrigation_advice"),
    ("Critical irrigation stages for wheat", "irrigation_advice"),
    ("Water requirement for paddy field", "irrigation_advice"),
    ("Should I irrigate today?", "irrigation_advice"),
    ("Drip irrigation schedule for vegetables", "irrigation_advice"),

    # pest_control
    ("How to control aphids in vegetables?", "pest_control"),
    ("Insect eating maize leaves armyworm", "pest_control"),
    ("Whitefly control in cotton crop", "pest_control"),
    ("Pesticide spray for caterpillars", "pest_control"),
    ("How to get rid of weeds in farm?", "pest_control"),

    # weather_query
    ("Will it rain in Pune today?", "weather_query"),
    ("Weather forecast for Mumbai", "weather_query"),
    ("Is it safe to spray pesticide in this weather?", "weather_query"),
    ("Rain probability this week", "weather_query"),

    # greeting
    ("Hello SmartCrop", "greeting"),
    ("Hi", "greeting"),
    ("Good morning", "greeting"),
    ("Namaste", "greeting"),
    ("Help me with my farming", "greeting")
]

def train():
    print("=" * 60)
    print("Training Smart Chat Intent Classifier & KCC Retrieval Index")
    print("=" * 60)

    # 1. Intent Classifier
    texts = [item[0] for item in INTENT_TRAINING_DATA]
    labels = [item[1] for item in INTENT_TRAINING_DATA]

    intent_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words='english')
    X_intent = intent_vectorizer.fit_transform(texts)

    intent_clf = LogisticRegression(C=5.0, max_iter=200, random_state=SEED)
    intent_clf.fit(X_intent, labels)

    train_preds = intent_clf.predict(X_intent)
    acc = float(accuracy_score(labels, train_preds))
    print(f"Intent Classification Training Accuracy: {acc * 100:.2f}%")

    # 2. Knowledge Base Retrieval Index over KCC Corpus
    with open("data/processed/kcc_faq_cleaned.json", "r", encoding="utf-8") as f:
        kcc_corpus = json.load(f)

    faq_texts = [item['query'] + " " + item['response'] for item in kcc_corpus]
    faq_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words='english')
    faq_matrix = faq_vectorizer.fit_transform(faq_texts)

    # Save artifacts
    bundle = {
        'intent_vectorizer': intent_vectorizer,
        'intent_classifier': intent_clf,
        'faq_vectorizer': faq_vectorizer,
        'faq_matrix': faq_matrix,
        'kcc_corpus': kcc_corpus,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "smart_chat_intent_model.pkl"))

    with open(os.path.join(MODELS_DIR, "smart_chat_metrics.json"), 'w') as f:
        json.dump({
            'model_name': 'RasaStyle_TFIDF_LogisticRegression',
            'intent_accuracy': acc,
            'corpus_size': len(kcc_corpus),
            'intents': list(set(labels)),
            'training_date': datetime.now().isoformat()
        }, f, indent=2)

    print("[OK] Smart Chat intent model and FAQ retrieval index saved.")

if __name__ == "__main__":
    train()
