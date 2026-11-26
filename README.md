
# 🧠 IntelliStroke – AI-Powered Stroke Risk Prediction System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Generative AI](https://img.shields.io/badge/Generative_AI-8A2BE2?style=for-the-badge)
![RAG](https://img.shields.io/badge/RAG-009688?style=for-the-badge)

## 📌 Project Overview

**IntelliStroke** is an AI-powered stroke risk prediction system that combines Machine Learning, Deep Learning, Generative AI, and Explainable AI to estimate stroke risk using patient health data.

The system uses a hybrid **CNN–LSTM architecture**, achieving a reported **97% accuracy and 0.91 F1-score** through comparative model evaluation and hyperparameter tuning.

It also integrates a **Retrieval-Augmented Generation (RAG)** based AI assistant that retrieves relevant medical knowledge using vector search and generates contextual explanations for model predictions.

---

## 🚀 Key Features

- **Stroke Risk Prediction:** Hybrid CNN–LSTM model for stroke risk classification.
- **End-to-End ML Pipeline:** Automated data preprocessing, feature engineering, normalization, dataset balancing, training, and evaluation.
- **Model Optimization:** Comparative model evaluation and hyperparameter tuning.
- **RAG-Based AI Assistant:** Retrieves relevant medical knowledge and generates contextual explanations using LLMs.
- **Vector Search:** Retrieves semantically relevant medical information.
- **Explainable AI (XAI):** Identifies important features contributing to model predictions.
- **Human-Readable Insights:** Converts complex prediction results into understandable explanations.

---

## 📊 Model Performance

| Evaluation Metric | Reported Result |
|-------------------|-----------------|
| Accuracy | 97% |
| F1-Score | 0.91 |
| Model | Hybrid CNN–LSTM |

The model was optimized through comparative model evaluation, dataset balancing, feature engineering, and hyperparameter tuning.

These results represent experimental project performance and do not establish clinical effectiveness.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Patient Health Data] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Normalization]
    D --> E[Hybrid CNN-LSTM Model]
    E --> F[Stroke Risk Prediction]
    E --> G[Explainable AI]
    F --> H[Prediction Context]
    G --> H
    H --> I[Vector Search]
    J[Medical Knowledge Base] --> I
    I --> K[Retrieved Medical Knowledge]
    H --> L[Large Language Model]
    K --> L
    L --> M[Human-Readable Explanation]
```

---

## ⚙️ Machine Learning Pipeline

The project follows an end-to-end machine learning workflow:

1. Data Collection
2. Data Cleaning
3. Data Preprocessing
4. Feature Engineering
5. Feature Normalization
6. Dataset Balancing
7. Model Training
8. Hyperparameter Tuning
9. Model Evaluation
10. Stroke Risk Prediction
11. Explainable AI and RAG-Based Insights

Dataset balancing and preprocessing should be performed without introducing data leakage into the evaluation dataset.

---

## 🧠 Hybrid CNN–LSTM Model

The prediction system combines two deep learning architectures:

### Convolutional Neural Network (CNN)

- Extracts important feature representations.
- Learns patterns from the input data.
- Generates features for further processing.

### Long Short-Term Memory (LSTM)

- Learns dependencies within the input representation.
- Processes features extracted by the CNN.
- Contributes to the final classification.

The hybrid architecture combines the capabilities of both models for stroke risk prediction.

---

## 🤖 RAG-Based AI Assistant

The system integrates Retrieval-Augmented Generation (RAG) to generate contextual explanations.

### RAG Workflow

1. Receive the model prediction and relevant context.
2. Search the medical knowledge base using vector search.
3. Retrieve relevant medical information.
4. Provide the retrieved context to the LLM.
5. Generate a human-readable explanation.

```mermaid
flowchart LR
    A[Prediction Context] --> B[Vector Search]
    C[Medical Knowledge Base] --> B
    B --> D[Retrieved Context]
    D --> E[LLM]
    A --> E
    E --> F[AI-Generated Explanation]
```

---

## 🔍 Explainable AI (XAI)

The explainability component helps users understand the factors influencing model predictions.

- Identifies important input features.
- Highlights factors contributing to predicted risk.
- Improves model transparency.
- Provides understandable prediction insights.

Feature importance reflects model behavior and does not necessarily establish medical causation.

---

## 🛠️ Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Model Architecture | CNN, LSTM |
| Generative AI | Large Language Models |
| Retrieval System | RAG, Vector Search |
| Model Interpretability | Explainable AI |

---

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/IntelliStroke.git
cd IntelliStroke
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 4. Install core dependencies

```bash
pip install tensorflow keras scikit-learn numpy pandas
```

If a requirements.txt file is available:

```bash
pip install -r requirements.txt
```

### 5. Configure the project

- Configure the dataset location.
- Install the required RAG and vector-search dependencies.
- Configure LLM API credentials, if required.
- Execute the model training or prediction scripts.

Do not commit API keys or identifiable patient data to GitHub.

---

## 🎯 Project Objectives

- Explore AI-based stroke risk prediction.
- Improve model performance using hybrid deep learning.
- Build an end-to-end machine learning pipeline.
- Integrate Generative AI with predictive machine learning.
- Improve prediction interpretability using Explainable AI.
- Generate contextual explanations using medical knowledge retrieval.

---

## 🔮 Future Enhancements

- Interactive web-based dashboard.
- Cloud deployment and REST API integration.
- Integration with additional medical datasets.
- Independent model validation.
- Advanced explainability techniques.
- Medical source citations in RAG-generated responses.
- Model monitoring and performance tracking.
- Improved data privacy and security.

---

## ⚠️ Disclaimer

IntelliStroke is developed for educational and research purposes only. It is not a clinically validated medical device and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## ⭐ Support

If you find this project interesting, consider giving it a star on GitHub.

**IntelliStroke — Machine Learning × Deep Learning × Generative AI × Explainable AI**
