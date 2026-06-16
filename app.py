import streamlit as st
import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Fake News Detection System")

news = st.text_area("Enter News Text")

if st.button("Predict"):

    news_vec = vectorizer.transform([news])
    prediction = model.predict(news_vec)

    if prediction[0] == "FAKE":
        st.error("This news is FAKE")
    else:
        st.success("This news is REAL")