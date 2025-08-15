import streamlit as st
import pickle
from utils.preprocessing import clean_text
import nltk

# Ensure stopwords are downloaded (only if missing)
try:
    from nltk.corpus import stopwords
    _ = stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

# ----------------------------
# Load trained model and vectorizer
# ----------------------------
@st.cache_data  # Cache to avoid reloading every time
def load_model():
    with open('model/logistic_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


model, vectorizer = load_model()

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review to predict whether its sentiment is **Positive** or **Negative**.")

# Input box
user_input = st.text_area("✍️ Enter your review here:")

if st.button("🔍 Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a review to predict.")
    else:
        # Preprocess
        cleaned_text = clean_text(user_input)
        # Vectorize
        vect_input = vectorizer.transform([cleaned_text])
        # Predict
        prediction = model.predict(vect_input)[0]
        prediction_proba = model.predict_proba(vect_input)[0]
        confidence = round(max(prediction_proba) * 100, 2)

        # Display result
        if prediction.lower() == "positive":
            st.success(f"✅ Predicted Sentiment: **{prediction.capitalize()}**")
        else:
            st.error(f"❌ Predicted Sentiment: **{prediction.capitalize()}**")

        st.info(f"📊 Confidence: {confidence}%")
