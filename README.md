# AI Fake News Detection (v1.0.0)

A robust, machine-learning-powered Fake News Detection engine built in Python. This repository represents the fully finalized Machine Learning pipeline and Terminal Deployment module.

This project was developed as an internship capstone and is structured for transition into a full-stack Next.js and FastAPI application in Version 2.

---

## 🏗️ Architecture

The project cleanly separates the **Machine Learning Pipeline** from the **Live Inference Layer**:

```mermaid
graph TD
    subgraph Data Pipeline
    A[Fake.csv / True.csv] --> B[Data Loader]
    B --> C[Text Cleaning & NLTK Preprocessing]
    C --> D[Feature Engineering: TF-IDF & BoW]
    end

    subgraph Model Training
    D --> E[GridSearchCV Hyperparameter Tuning]
    E --> F[Random Forest]
    E --> G[Logistic Regression]
    E --> H[KNN]
    E --> I[MLP Neural Net]
    end

    subgraph Live Deployment
    G -- "Selected as Best Model" --> J[Inference Engine]
    K[NewsAPI] --> L[Live Orchestrator]
    L --> J
    J -- "Extracts Coefficients" --> M[Explainable AI]
    end
```

---

## 📊 Model Evaluation Results

All models were evaluated across both Bag of Words (BoW) and TF-IDF representations. 

### Performance & Latency Trade-offs
While Random Forest achieved a slightly higher F1-score (~99.6%), **Logistic Regression (TF-IDF)** was selected as the final deployment model because it executes predictions in **0.007 seconds** (nearly 40x faster than Random Forest) with an F1-score of 99.09%.

![Model Performance](ml/outputs/figures/performance_comparison.png)

![Accuracy vs Latency](ml/outputs/figures/accuracy_vs_time.png)

---

## 🚀 Getting Started

### 1. Installation
This project requires Python 3.12+ (to avoid C-extension compilation issues on Windows).

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r ml/requirements.txt
```

### 2. Running the Training Pipeline
To retrain the models from scratch (Warning: Depending on hardware, this may take 15+ minutes):

```bash
python ml/src/run_phase5.py
```

### 3. Running Live Inference
To test the deployment orchestrator, you must provide a valid NewsAPI key. The script will fetch top US headlines and score them in real-time.

```bash
# Set your API Key
$env:NEWS_API_KEY="your_api_key_here"

# Run the live inference module
python ml/src/deployment/live_inference.py
```

#### Output Example:
```
Headline:
NASA discovers new habitable exoplanet in the Andromeda galaxy

Prediction:
FAKE NEWS ❌

Confidence:
63.35%

Model:
logistic_regression (tfidf)

Source:
Science Daily

Processing Time:
1.2909 seconds

Top Keywords:
'new' (influence: 1.13)
```

*(Note: Scientific articles may be flagged as FAKE because the training dataset is heavily composed of political news. The Explainability Layer correctly identifies that anomalous words like 'new' drove the prediction).*

---

## 🔜 Next Milestone (v2.0)
The next phase of this project will wrap this ML pipeline in a **FastAPI backend** and a **Next.js frontend**, introducing advanced modalities such as PDF parsing, Image OCR, and URL scraping.
