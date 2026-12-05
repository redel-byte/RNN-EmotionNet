# app.py
import re
import numpy as np
import streamlit as st
from keras.models import load_model
from keras.utils import pad_sequences
from rnn_emotionnet.preprocessing import encode_text

MODEL_PATH = r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\model\lstm.keras"
EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
MAX_LEN = 50  # adjust to whatever your training used

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

st.title("💬 EmotionNet — LSTM")

import joblib
vocab = joblib.load(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\artifacts\vocab.joblib")


text = st.text_area("Text", "I feel happy and excited!")
if st.button("Predict", type="primary"):
    ids = encode_text(text, vocab)
    if not ids:
        st.warning("Enter some words.")
        st.stop()
    x = pad_sequences([ids], maxlen=MAX_LEN, padding="post", truncating="post")
    probs = get_model().predict(x, verbose=0)[0]
    best = int(probs.argmax())
    st.metric("Emotion", EMOTIONS[best].capitalize())
    st.metric("Confidence", f"{probs[best]:.1%}")
    st.bar_chart({EMOTIONS[i].capitalize(): float(probs[i]) for i in range(6)})