"""
Next Word Prediction using LSTM - Streamlit Version
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Page config
st.set_page_config(page_title="Next Word Predictor - Hamlet", page_icon="🎭", layout="wide")

st.title("🎭 Next Word Prediction with LSTM")
st.markdown("### Trained on Shakespeare's *Hamlet*")

# Cache loading
@st.cache_resource
def load_artifacts():
    model = load_model("lstm_next_word_predictor.h5", compile=False)
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

try:
    model, tokenizer = load_artifacts()
    MAX_SEQUENCE_LEN = model.input_shape[1] + 1
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

def predict_next_word(text, temperature=0.7):
    text = text.lower().strip()
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    if len(token_list) >= MAX_SEQUENCE_LEN:
        token_list = token_list[-(MAX_SEQUENCE_LEN-1):]
    
    token_list = pad_sequences([token_list], maxlen=MAX_SEQUENCE_LEN-1, padding='pre')
    predictions = model.predict(token_list, verbose=0)[0]
    
    # Apply temperature
    predictions = np.log(predictions + 1e-7) / temperature
    exp_preds = np.exp(predictions)
    predictions = exp_preds / np.sum(exp_preds)
    
    predicted_index = np.argmax(predictions)
    
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    return None

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    temperature = st.slider("Temperature (creativity)", 0.5, 1.2, 0.7, 0.05)
    num_predictions = st.slider("Number of words to predict", 1, 10, 1)
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    - **Model:** LSTM with 2 layers
    - **Vocabulary:** 4,818 unique words
    - **Training data:** Complete Hamlet text
    - **Max sequence length:** 14 words
    """)

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    input_text = st.text_area("Enter your seed text:", 
                              "To be or not to be", 
                              height=100)
    
    if st.button("🔮 Predict Next Word", type="primary"):
        if input_text:
            with st.spinner("Thinking like Shakespeare..."):
                if num_predictions == 1:
                    next_word = predict_next_word(input_text, temperature)
                    if next_word:
                        st.success(f"**Next word:** {next_word}")
                    else:
                        st.error("Could not predict. Try a different phrase.")
                else:
                    result = input_text
                    current = input_text
                    for i in range(num_predictions):
                        next_word = predict_next_word(current, temperature)
                        if next_word:
                            result += f" **{next_word}**"
                            current += f" {next_word}"
                        else:
                            break
                    st.success(f"**Generated:** {result}")
        else:
            st.warning("Please enter some text.")

with col2:
    st.markdown("### 📝 Examples")
    examples = [
        "To be or not to be",
        "The king is",
        "Alas poor",
        "Good night sweet",
        "Something is rotten",
        "Oh that this too too"
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            input_text = ex
            st.rerun()

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Lower temperature = more predictable, Higher temperature = more creative")