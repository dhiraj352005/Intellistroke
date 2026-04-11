# # create_model.py

# import pandas as pd
# import numpy as np
# import pickle
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from imblearn.over_sampling import SMOTE
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense
# import warnings

# # Ignore warnings for a cleaner output
# warnings.filterwarnings('ignore', category=UserWarning)
# warnings.filterwarnings('ignore', category=FutureWarning)

# try:
#     # --- 1. Data Loading and Cleaning ---
#     print("--- Preparing Data ---")
    
#     # UPDATED PATH: Using the file path you provided.
#     # Make sure this is the exact and complete path to your CSV file.
#     # DATASET_PATH = 'C:/Users/dhira/Downloads/stroke data set' 
#     DATASET_PATH =  'C:/Users/dhira/Downloads/Intellistroke/stroke_prediction/data/healthcare-dataset-stroke-data.csv' 
#     df = pd.read_csv(DATASET_PATH)

#     df = df.drop('id', axis=1)
#     df['bmi'].fillna(df['bmi'].mean(), inplace=True)
#     if 'Other' in df['gender'].unique():
#         df = df[df['gender'] != 'Other']

#     # --- 2. Feature Encoding ---
#     label_encoders = {}
#     categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
#     for col in categorical_cols:
#         le = LabelEncoder()
#         df[col] = le.fit_transform(df[col])
#         label_encoders[col] = le

#     X = df.drop('stroke', axis=1)
#     y = df['stroke']

#     # --- 3. Train-Test Split ---
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
#     # --- 4. Data Balancing (SMOTE) ---
#     print("\n--- Balancing the training data using SMOTE ---")
#     smote = SMOTE(random_state=42)
#     X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

#     # --- 5. Feature Scaling ---
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train_resampled)
#     X_test_scaled = scaler.transform(X_test)

#     # --- 6. Reshape Data for CNN+LSTM Model ---
#     X_train_reshaped = np.reshape(X_train_scaled, (X_train_scaled.shape[0], X_train_scaled.shape[1], 1))
#     X_test_reshaped = np.reshape(X_test_scaled, (X_test_scaled.shape[0], X_test_scaled.shape[1], 1))
    
#     # --- 7. Model Building and Training ---
#     print("\n--- Building and Training Hybrid CNN+LSTM Model... ---")
#     model = Sequential([
#         Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train_reshaped.shape[1], 1)),
#         MaxPooling1D(pool_size=2),
#         LSTM(50, activation='relu'),
#         Dense(1, activation='sigmoid')
#     ])
#     model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
#     model.fit(X_train_reshaped, y_train_resampled, epochs=20, batch_size=32, verbose=1)

#     # --- 8. Model Evaluation ---
#     print("\n--- Evaluating Model on Test Data ---")
#     loss, accuracy = model.evaluate(X_test_reshaped, y_test, verbose=0)
#     print(f"Final Test Accuracy: {accuracy * 100:.2f}%")

#     # --- 9. Saving Model and Processors ---
#     print("\n--- Saving Model and Processors ---")
#     if not os.path.exists('model'):
#         os.makedirs('model')
        
#     model.save('model/stroke_prediction_balanced_model.h5')
#     with open('model/scaler_balanced.pkl', 'wb') as f:
#         pickle.dump(scaler, f)
#     with open('model/label_encoders_balanced.pkl', 'wb') as f:
#         pickle.dump(label_encoders, f)

#     print("--- All files saved successfully to the 'model' folder. ---")

# except FileNotFoundError:
#     print(f"\nERROR: Dataset file not found at the specified path!")
#     print(f"Please check that the file exists at: '{DATASET_PATH}'")
# except Exception as e:
#     print(f"\nAn unexpected error occurred: {e}")







# create_model.py

import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense

import warnings
warnings.filterwarnings('ignore')


try:
    print("\n--- Preparing Data ---")

    # ✅ Dynamic path (NO HARDCODING - interview level 🔥)
    BASE_DIR=os.path.dirname(__file__)
    DATASET_PATH=os.path.join(BASE_DIR,'data','healthcare-dataset-stroke-data.csv')

    df=pd.read_csv(DATASET_PATH)

    # --- Cleaning ---
    df=df.drop('id',axis=1)
    df['bmi'].fillna(df['bmi'].mean(),inplace=True)

    if 'Other' in df['gender'].unique():
        df=df[df['gender']!='Other']

    # --- Encoding ---
    label_encoders={}
    categorical_cols=['gender','ever_married','work_type','Residence_type','smoking_status']

    for col in categorical_cols:
        le=LabelEncoder()
        df[col]=le.fit_transform(df[col])
        label_encoders[col]=le

    X=df.drop('stroke',axis=1)
    y=df['stroke']

    # --- Split ---
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.2,random_state=42,stratify=y
    )

    # --- SMOTE ---
    print("\n--- Applying SMOTE ---")
    smote=SMOTE(random_state=42)
    X_train_res,y_train_res=smote.fit_resample(X_train,y_train)

    # --- Scaling ---
    scaler=StandardScaler()
    X_train_scaled=scaler.fit_transform(X_train_res)
    X_test_scaled=scaler.transform(X_test)

    # --- Reshape ---
    X_train_reshaped=np.reshape(X_train_scaled,(X_train_scaled.shape[0],X_train_scaled.shape[1],1))
    X_test_reshaped=np.reshape(X_test_scaled,(X_test_scaled.shape[0],X_test_scaled.shape[1],1))

    # --- Model ---
    print("\n--- Training CNN + LSTM Model ---")

    model=Sequential([
        Conv1D(filters=64,kernel_size=3,activation='relu',input_shape=(X_train_reshaped.shape[1],1)),
        MaxPooling1D(pool_size=2),
        LSTM(50,activation='relu'),
        Dense(1,activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train_reshaped,
        y_train_res,
        epochs=20,
        batch_size=32,
        verbose=1
    )

    # --- Evaluation ---
    print("\n--- Evaluating ---")
    loss,accuracy=model.evaluate(X_test_reshaped,y_test,verbose=0)
    print(f"Test Accuracy: {accuracy*100:.2f}%")

    # --- Save ---
    print("\n--- Saving Model & Files ---")

    MODEL_DIR=os.path.join(BASE_DIR,'model')
    os.makedirs(MODEL_DIR,exist_ok=True)

    model.save(os.path.join(MODEL_DIR,'stroke_prediction_balanced_model.h5'))

    with open(os.path.join(MODEL_DIR,'scaler_balanced.pkl'),'wb') as f:
        pickle.dump(scaler,f)

    with open(os.path.join(MODEL_DIR,'label_encoders_balanced.pkl'),'wb') as f:
        pickle.dump(label_encoders,f)

    print("\n✅ All files saved successfully inside 'model/' folder")

except FileNotFoundError:
    print("\n❌ Dataset file not found!")
    print(f"Expected path: {DATASET_PATH}")

except Exception as e:
    print(f"\n❌ Error: {e}")
    