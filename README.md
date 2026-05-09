# 🎭 Next Word Prediction using LSTM - Shakespeare's Hamlet

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Aditya8595/Next_Word_Predictor)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-black)](https://github.com/Adityajain8595/Next-Word-Predictor-LSTM.git)

## 📖 Overview

This project implements an LSTM-based Next Word Prediction model trained on **Shakespeare's Hamlet**. The model learns contextual patterns in Shakespearean English and predicts the most likely next word given an input phrase.

## 🧠 Model Architecture

- **Embedding Layer:** 100-dimensional word embeddings (4,818 vocab size)
- **LSTM Layer 1:** 128 units (return sequences=True)
- **LSTM Layer 2:** 128 units
- **Dense Layer:** Softmax output over 4,818 words

**Total Parameters:** 1,352,154 (5.16 MB)

## 📊 Training Details

- **Dataset:** Shakespeare's Hamlet (complete text)
- **Sequence Length:** 13 words (max 14-gram)
- **Epochs:** 50
- **Optimizer:** Adam
- **Loss Function:** Categorical Cross-entropy

## 🚀 Live Demo

Try it yourself on Hugging Face Spaces:  
🔗 **[LIVE DEMO LINK](https://huggingface.co/spaces/Aditya8595/Next_Word_Predictor)**

## 💻 Local Setup

### Prerequisites
- Python 3.8+
- TensorFlow 2.13+
- 2GB RAM minimum

### Installation

```bash
# Clone the repository
git clone https://github.com/Adityajain8595/Next-Word-Predictor-LSTM.git
cd Next-Word-Predictor-LSTM

# Install dependencies
pip install -r requirements.txt

# Run the app (choose one)
streamlit run streamlit_app.py