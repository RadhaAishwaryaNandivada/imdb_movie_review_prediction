import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load trained model
model = load_model("simplernn_imdb_model.h5")

# Load IMDB word index
with open("word_index.pkl", "rb") as f:
    word_index = pickle.load(f)

MAX_LEN = 100
UNK = 2  # IMDB unknown token index

def encode_review(text):
    words = text.lower().split()
    encoded = [word_index.get(word, UNK) for word in words]
    return encoded

st.title("IMDB Movie Review Sentiment Analysis")

review = st.text_area("Enter your movie review")

if st.button("Predict"):
    if review.strip() == "":
        st.warning("Please enter a review")
    else:
        encoded = encode_review(review)
        padded = pad_sequences([encoded], maxlen=MAX_LEN)

        prediction = model.predict(padded)[0][0]

        if prediction >= 0.5:
            st.success(f"Positive Review 😊 (Score: {prediction:.2f})")
        else:
            st.error(f"Negative Review 😞 (Score: {prediction:.2f})")
