# updated app.py

from flask import Flask, render_template,request
import mlflow
import pickle
import os
import pandas as pd

import numpy as np
import pandas as pd
import os
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def lemmatization(text):
    """Lemmatize the text."""
    lemmatizer = WordNetLemmatizer()
    text = text.split()
    text = [lemmatizer.lemmatize(word) for word in text]
    return " ".join(text)

def remove_stop_words(text):
    """Remove stop words from the text."""
    stop_words = set(stopwords.words("english"))
    text = [word for word in str(text).split() if word not in stop_words]
    return " ".join(text)

def removing_numbers(text):
    """Remove numbers from the text."""
    text = ''.join([char for char in text if not char.isdigit()])
    return text

def lower_case(text):
    """Convert text to lower case."""
    text = text.split()
    text = [word.lower() for word in text]
    return " ".join(text)

def removing_punctuations(text):
    """Remove punctuations from the text."""
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = text.replace('؛', "")
    text = re.sub('\s+', ' ', text).strip()
    return text

def removing_urls(text):
    """Remove URLs from the text."""
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def remove_small_sentences(df):
    """Remove sentences with less than 3 words."""
    for i in range(len(df)):
        if len(df.text.iloc[i].split()) < 3:
            df.text.iloc[i] = np.nan

def normalize_text(text):
    text = lower_case(text)
    text = remove_stop_words(text)
    text = removing_numbers(text)
    text = removing_punctuations(text)
    text = removing_urls(text)
    text = lemmatization(text)

    return text


# Set up DagsHub credentials for MLflow tracking (if available)
dagshub_token = os.getenv("DAGSHUB_PAT")

if dagshub_token:
    os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    dagshub_url = "https://dagshub.com"
    repo_owner = "campusx-official"
    repo_name = "mlops-mini-project"
    # Set up MLflow tracking URI
    mlflow.set_tracking_uri(f'{dagshub_url}/{repo_owner}/{repo_name}.mlflow')
else:
    print("[WARN] DAGSHUB_PAT environment variable not set. Running in local fallback mode.")

app = Flask(__name__)

# load model from model registry or locally
def get_latest_model_version(model_name):
    try:
        client = mlflow.MlflowClient()
        latest_version = client.get_latest_versions(model_name, stages=["Production"])
        if not latest_version:
            latest_version = client.get_latest_versions(model_name, stages=["None"])
        return latest_version[0].version if latest_version else None
    except Exception as e:
        print(f"[WARN] Error fetching model version from MLflow: {e}")
        return None

# Load model and vectorizer
model = None
vectorizer = None
model_source = "Local fallback"

# Try loading from MLflow registry
if dagshub_token:
    try:
        model_name = "my_model"
        model_version = get_latest_model_version(model_name)
        if model_version:
            model_uri = f'models:/{model_name}/{model_version}'
            model = mlflow.pyfunc.load_model(model_uri)
            model_source = "MLflow Model Registry"
            print("Successfully loaded model from MLflow registry.")
    except Exception as e:
        print(f"[WARN] Failed to load model from MLflow registry: {e}")

# Fall back to local model.pkl if MLflow registry fails or is not configured
if model is None:
    try:
        # Check parent folder and current folder for models/model.pkl
        model_path = 'models/model.pkl'
        if not os.path.exists(model_path) and os.path.exists('../models/model.pkl'):
            model_path = '../models/model.pkl'
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            model_source = "Local Pickle (models/model.pkl)"
            print(f"Successfully loaded model locally from {model_path}.")
    except Exception as e:
        print(f"[ERROR] Failed to load model locally: {e}")

# Load vectorizer locally
try:
    vectorizer_path = 'models/vectorizer.pkl'
    if not os.path.exists(vectorizer_path) and os.path.exists('../models/vectorizer.pkl'):
        vectorizer_path = '../models/vectorizer.pkl'
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
        print(f"Successfully loaded vectorizer locally from {vectorizer_path}.")
except Exception as e:
    print(f"[ERROR] Failed to load vectorizer locally: {e}")

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def send_prediction_email(text, sentiment):
    # Retrieve SMTP credentials from environment variables
    sender_email = os.getenv("SMTP_EMAIL")
    sender_password = os.getenv("SMTP_PASSWORD")
    recipient_email = "jayantray68@gmail.com"
    
    if not sender_email or not sender_password:
        return False, "SMTP credentials (SMTP_EMAIL and SMTP_PASSWORD) are not set in the environment variables."
        
    try:
        msg = MIMEMultipart()
        msg['From'] = f"Sentiment AI <{sender_email}>"
        msg['To'] = recipient_email
        msg['Subject'] = f"Sentiment Analysis Result: {sentiment}"
        
        body = f"""
Hello,

A new sentiment analysis prediction was performed.

Input Text:
----------------------------------------
{text}
----------------------------------------

Predicted Sentiment: {sentiment}

Best regards,
Sentiment Analysis Engine
"""
        msg.attach(MIMEText(body, 'plain'))
        
        # Connect to Gmail SMTP server
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        
        return True, "Email sent successfully to jayantray68@gmail.com!"
    except Exception as e:
        return False, f"SMTP Error: {str(e)}"

@app.route('/')
def home():
    return render_template('index.html', result=None, model_source=model_source)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return render_template('index.html', result=None, error="Model or Vectorizer is not loaded. Please train the model first.", model_source=model_source)

    text = request.form.get('text', '').strip()
    if not text:
        return render_template('index.html', result=None, error="Please enter some text.", model_source=model_source)

    # clean
    cleaned_text = normalize_text(text)

    # bow
    features = vectorizer.transform([cleaned_text])

    # Convert sparse matrix to DataFrame
    features_df = pd.DataFrame(features.toarray(), columns=[str(i) for i in range(features.shape[1])])

    # prediction
    try:
        result = model.predict(features_df)
        prediction_val = int(result[0])
        sentiment_label = "Happy" if prediction_val == 1 else "Sad"
        
        # Send email
        email_success, email_msg = send_prediction_email(text, sentiment_label)
        
        return render_template(
            'index.html',
            result=prediction_val,
            sentiment=sentiment_label,
            original_text=text,
            email_success=email_success,
            email_msg=email_msg,
            model_source=model_source
        )
    except Exception as e:
        return render_template('index.html', result=None, error=f"Prediction error: {str(e)}", model_source=model_source)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")