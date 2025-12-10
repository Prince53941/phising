import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- PAGE CONFIG ---
st.set_page_config(page_title="Phishing Link Detector", page_icon="🚫", layout="centered")

st.title("🚫 Phishing URL Detector")
st.markdown("""
This ML app analyzes URLs to detect if they are **Safe** or **Phishing** (Malicious).
It extracts features like URL length, special characters, and IP address usage to make a prediction.
""")

# --- 1. FEATURE EXTRACTION FUNCTION ---
# This is the "Data Science" part: converting text to numbers
def extract_features(url):
    features = []
    
    # 1. Length of URL
    features.append(len(url))
    
    # 2. Has IP Address? (e.g. http://192.168.1.1)
    # Regex for IPv4
    ip_pattern = r'(([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5]))'
    features.append(1 if re.search(ip_pattern, url) else 0)
    
    # 3. Has '@' Symbol? (Common in phishing to hide domains)
    features.append(1 if "@" in url else 0)
    
    # 4. Count of Dots (More than 3 often implies sub-sub-domains)
    features.append(url.count("."))
    
    # 5. Has 'https'? (1 if yes, 0 if no)
    features.append(1 if "https" in url else 0)
    
    # 6. Suspicious Keywords count
    suspicious_words = ["login", "signin", "verify", "update", "bank", "secure", "account"]
    count_sus = sum(1 for word in suspicious_words if word in url.lower())
    features.append(count_sus)
    
    return features

# --- 2. TRAIN MODEL (ON THE FLY) ---
@st.cache_resource
def train_model():
    # Small sample dataset for demonstration purposes
    # In a real project, you would load a CSV with thousands of rows
    data = [
        # Phishing Examples (Class 1)
        ("http://192.168.1.1/login", 1),
        ("http://secure-bank-update.com/verify", 1),
        ("http://paypal-security-alert.com", 1),
        ("http://google.com-account-login.info", 1),
        ("http://citibank.verify-update.net@10.0.0.1", 1),
        ("http://free-iphone-winner.net", 1),
        ("http://update-netflix-payment.com", 1),
        ("http://wellsfargo.com.secure-login.tk", 1),
        
        # Safe Examples (Class 0)
        ("https://www.google.com", 0),
        ("https://www.youtube.com", 0),
        ("https://www.wikipedia.org", 0),
        ("https://www.amazon.com", 0),
        ("https://github.com/streamlit", 0),
        ("https://www.nytimes.com", 0),
        ("https://pypi.org/project/pandas/", 0),
        ("https://stackoverflow.com", 0)
    ]
    
    df = pd.DataFrame(data, columns=["url", "label"])
    
    # Extract features for all URLs in training data
    X = np.array([extract_features(url) for url in df["url"]])
    y = df["label"].values
    
    # Train Model
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)
    
    return clf

model = train_model()

# --- 3. UI & PREDICTION ---
url_input = st.text_input("Enter a URL to check:", placeholder="e.g., http://secure-login.update.com")

if st.button("Analyze Link"):
    if not url_input:
        st.warning("Please enter a URL first.")
    else:
        # 1. Extract features from the user's input
        input_features = np.array([extract_features(url_input)])
        
        # 2. Predict
        prediction = model.predict(input_features)[0]
        probability = model.predict_proba(input_features)[0][1] # Prob of being Phishing
        
        # 3. Show Results
        st.write("---")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.write("### Verdict")
            if prediction == 1:
                st.error("🚨 PHISHING DETECTED")
                st.metric("Risk Score", f"{probability*100:.0f}%")
            else:
                st.success("✅ LOOKS SAFE")
                st.metric("Safety Score", f"{(1-probability)*100:.0f}%")
        
        with col2:
            st.write("### Why did the model think this?")
            # Display the extracted features to explain the logic (Explainable AI)
            feat_names = ["Length", "Has IP Address", "Has @ Symbol", "Dot Count", "Has HTTPS", "Suspicious Words"]
            feat_values = input_features[0]
            
            explanation_df = pd.DataFrame({
                "Feature": feat_names,
                "Value": feat_values
            })
            st.table(explanation_df)
            
            if feat_values[1] == 1:
                st.caption("⚠️ Using an IP address instead of a domain name is very suspicious.")
            if feat_values[2] == 1:
                st.caption("⚠️ The '@' symbol is often used to trick browsers into ignoring the first part of the URL.")

# --- SIDEBAR INFO ---
st.sidebar.header("About this Project")
st.sidebar.info("""
**Algorithm:** Random Forest Classifier
**Features Used:**
1. URL Length
2. Presence of IP Address
3. Special characters (@)
4. Sub-domain depth (dots)
5. HTTPS Security
6. Phishing Keyword Search
""")
