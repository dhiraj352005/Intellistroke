import os

# ✅ Remove TensorFlow warnings (MUST be before TF import)
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'

from flask import Flask,render_template,request,redirect,url_for
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import warnings

warnings.filterwarnings('ignore')

app=Flask(__name__)

# ✅ Dynamic paths
BASE_DIR=os.path.dirname(__file__)
MODEL_DIR=os.path.join(BASE_DIR,'model')

try:
    with open(os.path.join(MODEL_DIR,'label_encoders_balanced.pkl'),'rb') as f:
        label_encoders=pickle.load(f)

    with open(os.path.join(MODEL_DIR,'scaler_balanced.pkl'),'rb') as f:
        scaler=pickle.load(f)

    model=load_model(os.path.join(MODEL_DIR,'stroke_prediction_balanced_model.h5'))

    print("✅ Model and processors loaded successfully")

except FileNotFoundError:
    print("\n❌ ERROR: Model files not found!")
    print("👉 Run: python create_model.py")
    exit()


def predict_stroke_risk(new_data):
    try:
        features=[
            label_encoders['gender'].transform([new_data['gender']])[0],
            new_data['age'],
            new_data['hypertension'],
            new_data['heart_disease'],
            label_encoders['ever_married'].transform([new_data['ever_married']])[0],
            label_encoders['work_type'].transform([new_data['work_type']])[0],
            label_encoders['Residence_type'].transform([new_data['Residence_type']])[0],
            new_data['avg_glucose_level'],
            new_data['bmi'],
            label_encoders['smoking_status'].transform([new_data['smoking_status']])[0]
        ]

    except KeyError as e:
        raise KeyError(f"Missing encoder for: {e.args[0]}")

    features_array=np.array(features).reshape(1,-1)
    features_scaled=scaler.transform(features_array)

    # reshape for CNN+LSTM
    features_scaled=np.reshape(features_scaled,(1,10,1))

    prediction=model.predict(features_scaled,verbose=0)

    return prediction[0][0]


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict',methods=['POST'])
def predict():
    try:
        input_data={
            'gender':request.form['gender'],
            'age':float(request.form['age']),
            'hypertension':int(request.form['hypertension']),
            'heart_disease':int(request.form['heart_disease']),
            'ever_married':request.form['ever_married'],
            'work_type':request.form['work_type'],
            'Residence_type':request.form['Residence_type'],
            'avg_glucose_level':float(request.form['avg_glucose_level']),
            'bmi':float(request.form['bmi']),
            'smoking_status':request.form['smoking_status']
        }

        probability=predict_stroke_risk(input_data)

        if probability>=0.7:
            return redirect(url_for('stroke',severity="High Risk",probability=probability))
        elif probability>=0.4:
            return redirect(url_for('stroke',severity="Medium Risk",probability=probability))
        else:
            return redirect(url_for('nostroke',probability=probability))

    except Exception as e:
        return f"Error during prediction: {str(e)}"


@app.route('/stroke')
def stroke():
    severity=request.args.get('severity')
    probability=request.args.get('probability')
    return render_template(
        'stroke.html',
        severity=severity,
        probability=f"{float(probability)*100:.2f}%"
    )


@app.route('/nostroke')
def nostroke():
    probability=request.args.get('probability')
    return render_template(
        'nostroke.html',
        probability=f"{float(probability)*100:.2f}%"
    )


if __name__=='__main__':
    app.run(debug=True,use_reloader=False)

    