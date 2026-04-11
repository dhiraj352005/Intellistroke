import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import load_model
import warnings
import os

# Warnings ko ignore karein taaki output saaf dikhe
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

try:
    # --- Step 1: Load and Prepare Data ---
    print("--- Loading and preparing data... ---")
    # SAHI PATH: Sirf filename ka istemal karein
    DATASET_PATH = 'C:/Users/dhira/Downloads/stroke data set'
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(DATASET_PATH)
        
    df = pd.read_csv(DATASET_PATH)

    # Data Cleaning
    df = df.drop('id', axis=1)
    df['bmi'].fillna(df['bmi'].mean(), inplace=True)
    if 'Other' in df['gender'].unique():
        df = df[df['gender'] != 'Other']

    X = df.drop('stroke', axis=1)
    y = df['stroke']

    # Sirf test data ki zaroorat hai
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaler aur Encoders ko load karein
    with open('model/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model/label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)

    # Categorical columns ko transform karein
    for col in label_encoders:
        if col in X_test.columns:
            X_test[col] = label_encoders[col].transform(X_test[col])

    X_test_scaled = scaler.transform(X_test)

    # --- Step 2: Load the NEW CNN+LSTM Model ---
    print("--- Loading the new CNN+LSTM model... ---")
    new_model = load_model('model/stroke_prediction_cnn_lstm_model.h5')

    # --- Step 3: Reshape Data for the NEW CNN+LSTM Model ---
    X_test_reshaped_for_cnn = np.reshape(X_test_scaled, (X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

    # --- Step 4: Evaluate the Model ---
    print("\n--- Evaluating New CNN+LSTM Model Accuracy on Test Data ---")
    loss, accuracy = new_model.evaluate(X_test_reshaped_for_cnn, y_test, verbose=0)
    print(f"New CNN+LSTM Model - Final Test Accuracy: {accuracy * 100:.2f}%")

except FileNotFoundError as e:
    print(f"\nERROR: File not found! Make sure the file '{e.filename}' is in the correct folder.")
except Exception as e:
    print(f"\nAn error occurred: {e}")

