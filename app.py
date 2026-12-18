import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import pickle
import random
import librosa
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import load_model
import speech_recognition as sr
from PIL import Image
from datetime import datetime
from deepface import DeepFace
import google.generativeai as genai
from google.generativeai import types
import time
import base64
from io import BytesIO
import pandas as pd
import wave
import pyaudio
import json
import joblib

# Page configuration
st.set_page_config(
    page_title="Mental Health AI Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful modern UI
st.markdown("""
    <style>
            /* 1. Global text force to black */
    html, body, [data-testid="stWidgetLabel"], .st-emotion-cache-16idsys p {
        color: #000000 !important;
    }

    /* 2. Specific fix for headings and metrics */
    h1, h2, h3, [data-testid="stMetricLabel"] {
        color: #000000 !important;
    }

    /* 3. Specific fix for input fields (text inside boxes) */
    input, textarea {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    /* Main background with modern gradient */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Glassmorphism effect for containers */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    /* Text colors for better contrast */
    .st-emotion-cache-16idsys p {
        color: #2c3e50;
    }
    
    h1, h2, h3 {
        color: #2c3e50 !important;
        font-weight: 700 !important;
    }
    
    /* Modern button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 14px 35px;
        font-weight: 600;
        font-size: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Metric cards with modern design */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        margin: 15px 0;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.25);
    }
    
    /* Mental health status badges */
    .status-badge {
        display: inline-block;
        padding: 15px 35px;
        border-radius: 30px;
        font-weight: 700;
        margin: 10px;
        font-size: 18px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    
    .positive-state {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
    }
    
    .anxiety-detected {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    
    .depression-detected {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    
    .high-risk {
        background: linear-gradient(135deg, #ee0979 0%, #ff6a00 100%);
        color: white;
    }
    
    .neutral-state {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        color: #2c3e50;
    }
    
    /* Chat message styling */
    .chat-message {
        background: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 20px;
        margin: 15px 0;
        border-left: 5px solid;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    
    .chat-message:hover {
        transform: translateX(5px);
    }
    
    .user-message {
        border-left-color: #667eea;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
    }
    
    .bot-message {
        border-left-color: #38ef7d;
        background: linear-gradient(135deg, rgba(17, 153, 142, 0.1) 0%, rgba(56, 239, 125, 0.1) 100%);
    }
    
    /* Input fields with modern styling */
    .stTextInput>div>div>input {
        background: rgba(255, 255, 255, 0.9);
        color: #2c3e50;
        border: 2px solid rgba(102, 126, 234, 0.3);
        border-radius: 15px;
        padding: 12px 20px;
        transition: all 0.3s ease;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .stTextArea>div>div>textarea {
        background: rgba(255, 255, 255, 0.9);
        color: #2c3e50;
        border: 2px solid rgba(102, 126, 234, 0.3);
        border-radius: 15px;
        padding: 15px 20px;
        transition: all 0.3s ease;
    }
    
    .stTextArea>div>div>textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0.85) 100%);
        backdrop-filter: blur(10px);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(255, 255, 255, 0.6);
        border-radius: 20px;
        padding: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 15px;
        color: #2c3e50;
        font-weight: 600;
        padding: 12px 24px;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(102, 126, 234, 0.2);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Info boxes */
    .stAlert {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        border-left: 5px solid #667eea;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 15px;
        padding: 20px;
        border: 2px dashed rgba(102, 126, 234, 0.3);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    
/* ===== HIGH CONTRAST UI IMPROVEMENTS ===== */

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #101827 0%, #1e293b 100%) !important;
}

/* Main text */
.stApp, .stApp p, .stApp label,
.stApp span, .stApp li {
    color: #f1f5f9 !important;
}

/* Headings */
.stApp h1, .stApp h2, .stApp h3,
.stApp h4 {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827 !important;
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #1e293b !important;
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: #334155 !important;
    color: #ffffff !important;
    border-radius: 10px !important;
}

.stTabs [aria-selected="true"] {
    background: #7c3aed !important;
    color: #ffffff !important;
}

/* Text input and text area */
.stTextArea textarea,
.stTextInput input {
    background: #ffffff !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border: 2px solid #8b5cf6 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #ffffff !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: #ffffff !important;
    border: 1px solid #a78bfa !important;
    font-weight: 700 !important;
}

.stButton > button:hover {
    background: #6d28d9 !important;
    border-color: #ffffff !important;
}

/* Metric cards */
.metric-card {
    background: #273449 !important;
    border: 1px solid #64748b !important;
    color: #ffffff !important;
}

.metric-card h3,
.metric-card p {
    color: #ffffff !important;
}

/* Streamlit metric values */
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: #ffffff !important;
}

/* Captions */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #cbd5e1 !important;
}

/* Dividers */
hr {
    border-color: #64748b !important;
}

/* Fix Streamlit info and warning message visibility */
div[data-testid="stAlert"] {
    background-color: #25213f !important;
    border: 1px solid #7656c9 !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {
    color: #ffffff !important;
}

/* Improve general text visibility */
.stMarkdown p,
.stMarkdown li {
    color: #f1f1f5;
}


    
    </style>
""", unsafe_allow_html=True)

# Initialize session state
# Initialize session state
if 'text_signal_score' not in st.session_state:
    st.session_state.text_signal_score = None

if 'voice_signal_score' not in st.session_state:
    st.session_state.voice_signal_score = None

if 'face_signal_score' not in st.session_state:
    st.session_state.face_signal_score = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'is_recording' not in st.session_state:
    st.session_state.is_recording = False

if 'recorded_audio_path' not in st.session_state:
    st.session_state.recorded_audio_path = None

if 'is_recording' not in st.session_state:
    st.session_state.is_recording = False
if 'recorded_audio_path' not in st.session_state:
    st.session_state.recorded_audio_path = None

# Initialize Gemini API
@st.cache_resource


def initialize_gemini():
    try:
        api_key = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")

        if not api_key:
            st.error("Gemini API key is not configured.")
            return None

        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-2.5-flash")

    except Exception as e:
        st.error(f"Gemini initialization failed: {e}")
        return None



# Load models

@st.cache_resource
def load_ravdess_model():
    try:
        model_dir = os.path.join("models", "audio")

        model_path = os.path.join(
            model_dir, "ravdess_cnn_final.keras"
        )

        encoder_path = os.path.join(
            model_dir, "label_encoder.pkl"
        )

        config_path = os.path.join(
            model_dir, "audio_config.json"
        )

        model = load_model(model_path)
        encoder = joblib.load(encoder_path)

        with open(config_path, "r") as f:
            config = json.load(f)

        return model, encoder, config

    except Exception as e:
        st.error(f"Failed to load RAVDESS model: {e}")
        return None, None, None


@st.cache_resource
def load_facial_model():
    try:
        model_dir = os.path.join("models", "facial")

        model_path = os.path.join(
            model_dir, "facial_emotion_rf.joblib"
        )

        metadata_path = os.path.join(
            model_dir, "facial_model_metadata.json"
        )

        model = joblib.load(model_path)

        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        return model, metadata

    except Exception as e:
        st.error(f"Failed to load facial model: {e}")
        return None, None

    
@st.cache_resource

@st.cache_resource
def load_stress_model():
    try:
        model_dir = "anuj2527/mental-health-distilbert"

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        return model, tokenizer, device

    except Exception as e:
        st.error(f"Failed to load DistilBERT stress model: {e}")
        return None, None, None

# Audio recording function
def record_audio(duration=5, sample_rate=16000):
    """Record audio using speech_recognition with microphone"""
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone(sample_rate=sample_rate) as source:
            st.info("🎤 Adjusting for ambient noise... Please wait.")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            st.success("Recording started! Speak now...")
            
            # Record audio
            audio_data = recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                wav_data = audio_data.get_wav_data()
                tmp_file.write(wav_data)
                temp_path = tmp_file.name
            
            return temp_path, audio_data
    except sr.WaitTimeoutError:
        st.error("No speech detected. Please try again.")
        return None, None
    except Exception as e:
        st.error(f"Recording error: {e}")
        return None, None

# Audio processing functions
def extract_audio_features(data, sample_rate):
    mfcc = librosa.feature.mfcc(y=data, sr=sample_rate)
    return mfcc


    

def predict_ravdess_emotion(audio_path, model, encoder):
    try:
        # Match training audio preprocessing
        data, sample_rate = librosa.load(
            audio_path,
            sr=22050,
            duration=3
        )

        # Extract 40 MFCC coefficients
        mfcc = librosa.feature.mfcc(
            y=data,
            sr=sample_rate,
            n_mfcc=40
        )

        # Match training sequence length
        max_len = 130

        if mfcc.shape[1] < max_len:
            mfcc = np.pad(
                mfcc,
                ((0, 0), (0, max_len - mfcc.shape[1])),
                mode="constant"
            )
        else:
            mfcc = mfcc[:, :max_len]

        # Convert to float32 and add channel/batch dimensions
        features = np.array(mfcc, dtype=np.float32)
        features = features[..., np.newaxis]
        features = np.expand_dims(features, axis=0)

        # Predict
        probabilities = model.predict(features, verbose=0)

        predicted_index = int(np.argmax(probabilities[0]))
        emotion = encoder.inverse_transform(
            np.array([predicted_index])
        )[0]

        confidence = float(probabilities[0][predicted_index])

        return emotion, confidence

    except Exception as e:
        st.error(f"RAVDESS audio prediction failed: {e}")
        return None, None




    
def predict_stress_text(text, model, tokenizer, device):
    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=192
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)

        prediction = outputs.logits.argmax(dim=-1).item()
        confidence = float(probabilities[0][prediction].item())

        label = "Stress-related language detected" if prediction == 1 else "No stress-related language detected"

        return label, confidence

    except Exception as e:
        st.error(f"Stress prediction failed: {e}")
        return None, None


# Image emotion prediction
def predict_image_emotion(image):
    try:
        result = DeepFace.analyze(img_path=image, actions=['emotion'], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        emotion = result['dominant_emotion']
        confidence = result['emotion'][emotion] / 100.0
        return emotion, confidence
    except Exception as e:
        return "neutral", 0.5

# Map emotions to mental health conditions
def emotion_to_mental_health(emotion, confidence):
    """Map detected emotions to mental health conditions"""
    
    # Depression indicators
    depression_emotions = ["sad", "disgust"]
    
    # Anxiety indicators
    anxiety_emotions = ["fear", "angry"]
    
    # Positive state indicators
    positive_emotions = ["happy", "love", "calm"]
    
    if emotion in depression_emotions:
        if confidence > 0.7:
            return "Severe Depression Risk", "high-risk", -20
        elif confidence > 0.5:
            return "Depression Detected", "depression-detected", -15
        else:
            return "Mild Depression Signs", "depression-detected", -10
            
    elif emotion in anxiety_emotions:
        if confidence > 0.7:
            return "High Anxiety Risk", "high-risk", -18
        elif confidence > 0.5:
            return "Anxiety Detected", "anxiety-detected", -12
        else:
            return "Mild Anxiety Signs", "anxiety-detected", -8
            
    elif emotion in positive_emotions:
        return "Positive Mental State", "positive-state", 10
    else:
        return "Neutral State", "neutral-state", 0

# Combined multi-modal analysis

def analyze_multimodal(
    audio_emotion=None, audio_conf=0,
    text_emotion=None, text_conf=0,
    video_emotion=None, video_conf=0
):
    results = []
    modality_scores = []

    # Text research signal
    if text_emotion:
        if "stress-related language detected" in str(text_emotion).lower():
            text_score = float(text_conf) * 100
        else:
            text_score = (1 - float(text_conf)) * 100

        results.append({
            "modality": "Text",
            "prediction": str(text_emotion),
            "score": float(text_conf),
            "research_signal": text_score
        })
        modality_scores.append(text_score)

    # Voice emotion-based research signal
    if audio_emotion:
        high_signal = ["sad", "fearful", "angry", "disgust"]

        if str(audio_emotion).lower() in high_signal:
            audio_score = float(audio_conf) * 100
        else:
            audio_score = (1 - float(audio_conf)) * 100

        results.append({
            "modality": "Voice",
            "prediction": str(audio_emotion),
            "score": float(audio_conf),
            "research_signal": audio_score
        })
        modality_scores.append(audio_score)

    # Facial emotion-based research signal
    if video_emotion:
        high_signal = ["sad", "fear", "angry", "disgust"]

        if str(video_emotion).lower() in high_signal:
            face_score = float(video_conf) * 100
        else:
            face_score = (1 - float(video_conf)) * 100

        results.append({
            "modality": "Face",
            "prediction": str(video_emotion),
            "score": float(video_conf),
            "research_signal": face_score
        })
        modality_scores.append(face_score)

    if not modality_scores:
        return {
            "summary": "No valid modality predictions available.",
            "results": [],
            "overall_score": None
        }

    overall_score = sum(modality_scores) / len(modality_scores)

    summary = (
        "Multimodal research signal index: "
        f"{overall_score:.1f}/100. "
        "This is a heuristic combination of model outputs, "
        "not a clinical assessment."
    )

    return {
        "summary": summary,
        "results": results,
        "overall_score": overall_score
    }

def calculate_fusion_score(text_score=None, voice_score=None, face_score=None):

    weights = {
        "text": 0.40,
        "voice": 0.30,
        "face": 0.30
    }

    available_scores = {
        "text": text_score,
        "voice": voice_score,
        "face": face_score
    }

    weighted_total = 0
    total_weight = 0

    for modality, score in available_scores.items():
        if score is not None:
            score = max(0, min(100, float(score)))
            weighted_total += score * weights[modality]
            total_weight += weights[modality]

    if total_weight == 0:
        return None

    return weighted_total / total_weight

# Chatbot response
def get_chatbot_response(message, gemini_client, condition=None):
    try:
        prompt = f"""
        You are a compassionate and supportive AI wellness assistant.

        The user has shared: "{message}"

        Research model output:
        {condition if condition else "No text analysis available."}

        IMPORTANT:
        - Treat the model output only as a research signal.
        - Do not diagnose depression, anxiety, or any mental health condition.
        - Do not assume the model prediction is accurate.
        - Respond empathetically and naturally.
        - Offer practical, evidence-informed coping strategies when appropriate.
        - Encourage professional support if the user describes persistent distress.
        - If the user mentions immediate danger or self-harm,
          encourage them to contact emergency services or a trusted person.

        Keep your response warm, conversational, and under 150 words.
        """

        response = gemini_client.generate_content(prompt)
        return response.text.strip()

    except Exception as e:
        return "I'm sorry, I couldn't generate a response right now. Please try again."
# Main app
def main():
    # Header
    st.markdown("""
        <div style='text-align: center; padding: 30px 0;'>
            <h1 style='font-size: 3.5em; margin-bottom: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                🧠Mental Health AI Assistant
            </h1>
            <p style='color: #5a6c7d; font-size: 1.3em; font-weight: 500;'>
                AI-Powered Depression & Anxiety Detection System
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load models
    gemini_client = initialize_gemini()
   
    ravdess_model, ravdess_encoder, ravdess_config = load_ravdess_model()
    facial_model, facial_metadata = load_facial_model()

    

    stress_model, stress_tokenizer, stress_device = load_stress_model()


    
    # Sidebar
       # Sidebar
    with st.sidebar:
        st.markdown(
            "<h2 style='text-align: center;'>🧠 Multimodal AI Research</h2>",
            unsafe_allow_html=True
        )

        st.markdown("---")

        st.markdown("### About the Project")

        st.info(
            "This AI research prototype analyzes facial expressions, "
            "voice emotions, and stress-related language using "
            "machine learning and deep learning models."
        )

        st.caption(
            "This application is for research and educational purposes. "
            "It does not diagnose depression, anxiety, or other "
            "mental health conditions."
        )

        # Overall Fusion Score
        st.markdown("---")
        st.markdown("### 🧠 Multimodal Analysis")

        fusion_score = calculate_fusion_score(
            text_score=st.session_state.text_signal_score,
            voice_score=st.session_state.voice_signal_score,
            face_score=st.session_state.face_signal_score
        )

        if fusion_score is not None:
            st.metric(
                "Overall Research Score",
                f"{fusion_score:.1f}/100"
            )

            st.progress(fusion_score / 100)

            st.caption("Late Fusion: Text 40% | Voice 30% | Face 30%")
        else:
            st.info("Analyze text, voice, or face to generate a score.")

        st.caption(
            "Research indicator only. Not a clinical diagnosis."
        )

        st.markdown("---")

        if st.button("Reset Session", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.is_recording = False
            st.session_state.recorded_audio_path = None
            st.session_state.text_signal_score = None
            st.session_state.voice_signal_score = None
            st.session_state.face_signal_score = None
            st.rerun()

    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Chat Therapy",
        "🎤 Voice Analysis",
        "📹 Video Analysis",
        "📝 Text Analysis",
        "🖼️ Image Analysis"
    ])
    # Tab 1: Chat Therapy
    with tab1:
        st.markdown("<h2>💬 Talk to Your AI Assitant system</h2>", unsafe_allow_html=True)
        
        # Display chat history
        for chat in st.session_state.chat_history:
            st.markdown(f"""
                <div class='chat-message user-message'>
                    <strong style='color: #667eea;'>You:</strong> {chat['user']}
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <div class='chat-message bot-message'>
                    <strong style='color: #38ef7d;'>Therapist:</strong> {chat['bot']}<br>
                    <small style='color: #000000; font-size: 0.85em;'>
                        Assessment: {chat['condition']}
                    </small>
                </div>
            """, unsafe_allow_html=True)
        
        # Chat input
                # Chat input
        user_message = st.text_input(
            "Share your thoughts...",
            key="chat_input",
            placeholder="How are you feeling today?"
        )

        if st.button("Send Message", key="send_chat"):
            if user_message.strip() and stress_model is not None:
                with st.spinner("Analyzing your message..."):

                    stress_label, stress_confidence = predict_stress_text(
                        user_message,
                        stress_model,
                        stress_tokenizer,
                        stress_device
                    )

                    bot_response = get_chatbot_response(
                        user_message,
                        gemini_client,
                        stress_label
                    )

                    st.session_state.chat_history.append({
                        'user': user_message,
                        'bot': bot_response,
                        'condition': stress_label
                    })

                    st.rerun()
            else:
                st.warning("Enter a message or check that the stress model loaded.")
    # Tab 2: Voice Analysis
    with tab2:
       
        st.markdown("<h2>🎤 Voice Emotion Analysis</h2>", unsafe_allow_html=True)

        st.info(
            "Analyze voice using the RAVDESS CNN deep-learning model. "
            "You can record live audio or upload an audio file."
        )

        st.session_state.setdefault("recorded_audio_path", None)

        voice_mode = st.radio(
            "Select Input Mode",
            ["🎙️ Live Recording", "📤 Upload Audio File"],
            horizontal=True,
            key="ravdess_voice_mode"
        )

        def display_ravdess_result(audio_path):
            if ravdess_model is None or ravdess_encoder is None:
                st.error("RAVDESS model could not be loaded.")
                return

            with st.spinner("Analyzing voice emotion..."):
                emotion, confidence = predict_ravdess_emotion(
                    audio_path,
                    ravdess_model,
                    ravdess_encoder
                )

            if emotion is not None:

                 # Save voice research signal for multimodal fusion
                high_signal = ["sad", "fearful", "angry", "disgust"]

                if str(emotion).lower() in high_signal:
                    st.session_state.voice_signal_score = confidence * 100
                else:
                    st.session_state.voice_signal_score = (1 - confidence) * 100

                st.success("Voice analysis completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Emotion",
                        str(emotion).capitalize()
                    )

                with col2:
                    st.metric(
                        "Model Score",
                        f"{confidence:.1%}"
                    )

                st.caption(
                    "This is an acted-emotion classification score, "
                    "not a clinical depression or anxiety assessment."
                )

        if voice_mode == "🎙️ Live Recording":

            st.markdown("### Record Your Voice")
            st.info("Recording duration: 5 seconds")

            col1, col2 = st.columns(2)

            with col1:
                if st.button("Start Recording", key="ravdess_start"):
                    with st.spinner("Recording..."):
                        audio_path, audio_data = record_audio(duration=5)

                    if audio_path:
                        st.session_state.recorded_audio_path = audio_path
                        st.success("Recording completed!")

            with col2:
                if st.button("Clear Recording", key="ravdess_clear"):
                    st.session_state.recorded_audio_path = None
                    st.info("Recording cleared.")

            if st.session_state.recorded_audio_path:
                st.audio(st.session_state.recorded_audio_path)

                if st.button(
                    "Analyze Live Recording",
                    key="ravdess_live_analyze"
                ):
                    display_ravdess_result(
                        st.session_state.recorded_audio_path
                    )

        else:

            st.markdown("### Upload Audio File")

            audio_file = st.file_uploader(
                "Choose an audio file",
                type=["wav", "mp3"],
                key="ravdess_upload"
            )

            if audio_file:
                st.audio(audio_file)

                if st.button(
                    "Analyze Uploaded Audio",
                    key="ravdess_file_analyze"
                ):
                    tmp_path = None

                    try:
                        suffix = os.path.splitext(audio_file.name)[1] or ".wav"

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=suffix
                        ) as tmp:
                            tmp.write(audio_file.getvalue())
                            tmp_path = tmp.name

                        display_ravdess_result(tmp_path)

                    except Exception as e:
                        st.error(f"Audio analysis failed: {e}")

                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.unlink(tmp_path)

    
    # Tab 3: Video Analysis
    with tab3:
        st.markdown("<h2>Video Emotion Detection</h2>", unsafe_allow_html=True)
        
        video_mode = st.radio("Select Mode", ["Real-Time Camera", "Upload Video"], horizontal=True)
        
        if video_mode == "Real-Time Camera":
            st.markdown("<h3>Real-Time Facial Analysis</h3>", unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                start_video = st.button("Start Camera", key="start_camera")
                stop_video = st.button("Stop Camera", key="stop_camera")
                
                video_placeholder = st.empty()
                result_placeholder = st.empty()
            
            with col2:
                st.markdown("<h3>Live Assessment</h3>", unsafe_allow_html=True)
                stats_placeholder = st.empty()
            
            if start_video:
                cap = cv2.VideoCapture(0)
                frame_count = 0
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame = cv2.flip(frame, 1)
                    
                    if frame_count % 30 == 0:
                        try:
                            emotion, confidence = predict_image_emotion(frame)

                            if emotion:
                                cv2.putText(
                                    frame,
                                    f"Emotion: {emotion}",
                                    (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7,
                                    (0, 255, 0),
                                    2
                                )

                                result_placeholder.markdown(
                                    f"### Detected Emotion: {str(emotion).capitalize()}"
                                )

                                stats_placeholder.markdown(
                                    f"""
                                    <div class='metric-card'>
                                        <p><strong>Frame:</strong> {frame_count}</p>
                                        <p><strong>Emotion Score:</strong> {confidence:.1%}</p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )

                        except Exception as e:
                            print(f"Frame analysis error: {e}")

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                    frame_count += 1

                    if stop_video:
                        break

                cap.release()
                    
                    
        
        else:  # Upload Video
            st.markdown("<h3>Upload Video for Comprehensive Analysis</h3>", unsafe_allow_html=True)
            st.info("Analyzes facial expressions, voice tone, and speech content together")
            
            video_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'], key="video_upload")
            
            if video_file:
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.video(video_file)
                
                with col2:
                    if st.button("Analyze Video", key="analyze_video"):
                        with st.spinner("Processing video..."):
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
                                tmp_video.write(video_file.read())
                                video_path = tmp_video.name
                            
                            audio_path = video_path.replace('.mp4', '.wav')
                            os.system(f'ffmpeg -i {video_path} -vn -acodec pcm_s16le -ar 16000 -ac 1 {audio_path} -y 2>/dev/null')
                            
                            video_emotions = []
                            audio_emotion = None
                            audio_confidence = 0
                            text_emotion = None
                            text_confidence = 0
                            transcription = ""
                            
                            # Video Analysis
                            cap = cv2.VideoCapture(video_path)
                            frame_count = 0
                            analyzed_frames = 0
                            
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            while cap.isOpened() and analyzed_frames < 10:
                                ret, frame = cap.read()
                                if not ret:
                                    break
                                
                                if frame_count % 30 == 0:
                                    try:
                                        emotion, confidence = predict_image_emotion(frame)
                                        video_emotions.append((emotion, confidence))
                                        analyzed_frames += 1
                                        progress_bar.progress(analyzed_frames / 10)
                                        status_text.text(f"Analyzing frame {analyzed_frames}/10...")
                                    except:
                                        pass
                                
                                frame_count += 1
                            
                            cap.release()
                            
                            # Audio Analysis
                            if os.path.exists(audio_path) and ravdess_model and ravdess_encoder:
                                status_text.text("Analyzing voice emotion...")
                                try:
                                    audio_emotion, audio_confidence = predict_ravdess_emotion(
                                        audio_path,
                                        ravdess_model,
                                        ravdess_encoder
                                    )

                                    if audio_emotion:
                                        high_signal = ["sad", "fearful", "angry", "disgust"]

                                        if str(audio_emotion).lower() in high_signal:
                                            st.session_state.voice_signal_score = audio_confidence * 100
                                        else:
                                            st.session_state.voice_signal_score = (1 - audio_confidence) * 100

                                except Exception as e:
                                    st.warning(f"Voice analysis unavailable: {e}")
                            # Text Analysis
                            if os.path.exists(audio_path):
                                status_text.text("Transcribing speech...")
                                try:
                                    recognizer = sr.Recognizer()

                                    with sr.AudioFile(audio_path) as source:
                                        audio_data = recognizer.record(source)

                                    transcription = recognizer.recognize_google(audio_data)

                                    if transcription and stress_model is not None and stress_tokenizer is not None:
                                        status_text.text("Analyzing transcribed text...")

                                        text_emotion, text_confidence = predict_stress_text(
                                            transcription,
                                            stress_model,
                                            stress_tokenizer,
                                            stress_device
                                        )

                                except Exception as e:
                                    transcription = "Could not transcribe audio"
                                    st.warning(f"Text analysis unavailable: {e}")
                            # Get average video emotion
                            video_emotion = None
                            video_confidence = 0
                            if video_emotions:
                                emotion_scores = {}
                                for emo, conf in video_emotions:
                                    if emo not in emotion_scores:
                                        emotion_scores[emo] = []
                                    emotion_scores[emo].append(conf)
                                
                                avg_emotions = {emo: np.mean(confs) for emo, confs in emotion_scores.items()}
                                video_emotion = max(avg_emotions, key=avg_emotions.get)
                                video_confidence = avg_emotions[video_emotion]
                            
                            # Combined Analysis
                                                
                            analysis_result = analyze_multimodal(
                                audio_emotion=audio_emotion,
                                audio_conf=audio_confidence,
                                text_emotion=text_emotion,
                                text_conf=text_confidence,
                                video_emotion=video_emotion,
                                video_conf=video_confidence
                            )

                            st.markdown("### Multimodal Research Results")

                            st.info(analysis_result["summary"])
                            if analysis_result["overall_score"] is not None:
                                st.markdown("### Overall Multimodal Research Score")
                                st.metric(
                                    label="Combined Research Signal",
                                        value=f"{analysis_result['overall_score']:.1f}/100"
                                            )

                                st.caption(
                                    "This is a heuristic research index combining available model outputs. "
                                     "It is not a clinical score or diagnosis."
                                        )

                            if analysis_result["results"]:
                                for item in analysis_result["results"]:
                                    st.markdown(f"**{item['modality']}**")
                                    st.write(f"Prediction: {item['prediction']}")
                                    st.write(f"Model Score: {item['score']:.1%}")

                            st.caption(
                                "These are separate model predictions for research purposes, "
                                "not a clinical depression or anxiety assessment."
                            )

                            # Cleanup
                            
                            os.unlink(video_path)
                            if os.path.exists(audio_path):
                                os.unlink(audio_path)
                            
                            progress_bar.empty()
                            status_text.empty()
                            
                                                        # Display Results
                            st.markdown("### Comprehensive Analysis Results")

                            if video_emotion:
                                st.markdown("#### Facial Analysis")
                                st.write(f"Predicted Emotion: {video_emotion}")
                                st.write(f"Model Score: {video_confidence:.1%}")

                            if audio_emotion:
                                st.markdown("#### Voice Analysis")
                                st.write(f"Predicted Emotion: {audio_emotion}")
                                st.write(f"Model Score: {audio_confidence:.1%}")

                            if text_emotion:
                                st.markdown("#### Text Analysis")
                                st.write(f"Prediction: {text_emotion}")
                                st.write(f"Model Score: {text_confidence:.1%}")

                            if transcription and transcription != "Could not transcribe audio":
                                st.markdown("#### Speech Transcription")
                                st.write(transcription)

                            st.info(
                                "These results are separate research-model predictions. "
                                "They do not diagnose depression or anxiety."
                            )
    # Tab 4: Text Analysis
    with tab4:
        st.markdown("<h2>Text-Based Mental Health Analysis</h2>", unsafe_allow_html=True)
        
        text_input = st.text_area("Share your thoughts...", height=150, 
                                  placeholder="Express how you're feeling...")
        
        if st.button("Analyze Text", key="analyze_text"):
                    if text_input.strip() and stress_model is not None:
                        with st.spinner("Analyzing stress-related language..."):
                            stress_label, stress_confidence = predict_stress_text(
                        text_input,
                        stress_model,
                        stress_tokenizer,
                        stress_device
                    )

                    if stress_label is not None:
                        st.markdown("### Text Analysis Results")
                        st.success(stress_label)

                        st.metric(
                            "Model Score",
                            f"{stress_confidence:.1%}"
                        )

                        if str(stress_label).strip().lower() == "stress-related language detected":
                            st.session_state.text_signal_score = stress_confidence * 100
                        else:
                            st.session_state.text_signal_score = (1 - stress_confidence) * 100

                        st.caption(
                            "This model identifies stress-related language patterns. "
                            "It is a research prediction, not a clinical diagnosis."
                        )
                    else:
                        st.warning(
                            "Enter some text first or check that the stress model loaded."
                        )
        if st.button("Analyze Stress", key="analyze_stress"):
            if text_input.strip() and stress_model is not None:
                with st.spinner("Analyzing stress-related language..."):
                    stress_label, stress_confidence = predict_stress_text(
                        text_input,
                        stress_model,
                        stress_tokenizer,
                        stress_device
                    )

                if stress_label is not None:
                    st.markdown(f"**Result:** {stress_label}")
                    st.metric(
                        "Model confidence",
                        f"{stress_confidence:.1%}"
                    )

                    st.caption(
                        "Confidence reflects the model's prediction, "
                        "not the probability that you have a mental health condition."
                    )
            else:
                st.warning("Enter some text first or check that the stress model loaded.")

    # Tab 5: Image Analysis
    with tab5:
        st.markdown("<h2>Facial Expression Analysis</h2>", unsafe_allow_html=True)
        
        image_file = st.file_uploader("Upload a photo", type=['jpg', 'jpeg', 'png'], key="image_upload")
        
        if image_file:
            col1, col2 = st.columns(2)
            
            with col1:
                image = Image.open(image_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                
                if st.button("Analyze Image", key="analyze_image"):
                    with st.spinner("Analyzing facial expression..."):
                        img_array = np.array(image)
                        emotion, confidence = predict_image_emotion(img_array)
                        if emotion:
                            high_signal = ["sad", "fear", "angry", "disgust"]

                            if str(emotion).lower() in high_signal:
                                st.session_state.face_signal_score = confidence * 100
                            else:
                                st.session_state.face_signal_score = (1 - confidence) * 100

                        st.markdown("### Facial Emotion Results")

                        if emotion:
                            st.success("Facial analysis completed!")

                            col_a, col_b = st.columns(2)

                            with col_a:
                                st.metric(
                                    "Predicted Emotion",
                                    str(emotion).capitalize()
                                )

                            with col_b:
                                st.metric(
                                    "Model Score",
                                    f"{confidence:.1%}"
                                )

                            st.caption(
                                "This is a facial emotion prediction, "
                                "not a depression or anxiety diagnosis."
                            )
                        else:
                            st.warning(
                                "No facial emotion could be detected."
                            )


    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; padding: 20px;'>
            <p style='color: #7f8c8d; font-size: 1.1em;'>
                <strong>Important:</strong> This AI is a supportive screening tool, not a diagnostic instrument or replacement for professional mental health care.
            </p>
            <p style='color: #7f8c8d;'>
                If you're experiencing a mental health crisis, please contact a mental health professional or crisis helpline immediately.
            </p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()