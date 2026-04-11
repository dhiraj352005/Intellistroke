import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

# Ignore warnings for a cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

def generate_confusion_matrix():
    """
    Loads the trained model and test data, then generates and saves a confusion matrix plot.
    """
    try:
        # --- 1. Load Model, Processors, and Dataset with CORRECTED PATHS ---
        print("--- Loading necessary files... ---")

        # CORRECTED PATH: Point to files inside the 'stroke_prediction/model/' directory
        model_path = os.path.join('stroke_prediction', 'model', 'stroke_prediction_balanced_model.h5')
        scaler_path = os.path.join('stroke_prediction', 'model', 'scaler_balanced.pkl')
        encoders_path = os.path.join('stroke_prediction', 'model', 'label_encoders_balanced.pkl')
        
        # CORRECTED PATH: Point to the CSV inside the 'stroke_prediction/data/' directory
        dataset_path = os.path.join('stroke_prediction', 'data', 'healthcare-dataset-stroke-data.csv')

        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        with open(encoders_path, 'rb') as f:
            label_encoders = pickle.load(f)

        df = pd.read_csv(dataset_path)

        # --- 2. Prepare the Test Data ---
        print("--- Preparing test data... ---")
        df = df.drop('id', axis=1)
        df['bmi'].fillna(df['bmi'].mean(), inplace=True)
        if 'Other' in df['gender'].unique():
            df = df[df['gender'] != 'Other']

        X = df.drop('stroke', axis=1)
        y = df['stroke']

        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        X_test = X_test.copy()

        for col, le in label_encoders.items():
            if col in X_test.columns:
                X_test[col] = le.transform(X_test[col])

        X_test_scaled = scaler.transform(X_test)
        X_test_reshaped = np.reshape(X_test_scaled, (X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

        # --- 3. Make Predictions ---
        print("--- Making predictions... ---")
        y_pred_proba = model.predict(X_test_reshaped)
        y_pred = (y_pred_proba > 0.5).astype("int32")

        # --- 4. Generate and Plot the Confusion Matrix ---
        print("--- Generating confusion matrix plot... ---")
        cm = confusion_matrix(y_test, y_pred)
        class_names = ['No Stroke', 'Stroke']

        plt.figure(figsize=(6, 5))
        heatmap = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                              xticklabels=class_names, yticklabels=class_names)

        heatmap.set_title('Confusion Matrix for Hybrid CNN+LSTM Model\n', fontsize=14, pad=12)
        heatmap.set_xlabel('Predicted Label', fontsize=12)
        heatmap.set_ylabel('Actual Label', fontsize=12)

        plt.savefig('confusion_matrix_cnn_lstm.png', dpi=300, bbox_inches='tight')
        
        print("\nSuccess! Confusion matrix plot saved as 'confusion_matrix_cnn_lstm.png'")
        plt.show()

    except FileNotFoundError as e:
        print(f"\nERROR: A required file was not found: {e.filename}")
        print("Please ensure your file structure is correct, for example:")
        print("- 'stroke_prediction/data/healthcare-dataset-stroke-data.csv'")
        print("- 'stroke_prediction/model/stroke_prediction_balanced_model.h5'")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

if __name__ == '__main__':
    generate_confusion_matrix()


    