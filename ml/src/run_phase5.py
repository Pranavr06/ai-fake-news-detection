import os
import sys
import pandas as pd
import scipy.sparse as sp
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models import LogisticRegressionModel, KNNModel, RandomForestModel, MLPModel
from src.evaluation import ModelEvaluator
from src.config import PROCESSED_DATA_DIR, LABEL_COL, REPORTS_DIR

def main():
    print("=== Phase 5: Model Training and Evaluation Framework ===")
    
    # 1. Load Data
    print("Loading target labels...")
    df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_data_dedup.csv")
    y = df[LABEL_COL]
    
    print("Loading feature matrices...")
    bow_matrix = sp.load_npz(PROCESSED_DATA_DIR / "bow_matrix.npz")
    tfidf_matrix = sp.load_npz(PROCESSED_DATA_DIR / "tfidf_matrix.npz")
    
    # Initialize the two evaluators (one for TF-IDF, one for BoW)
    # They both use RANDOM_SEED and identical stratify splits, so the training sets are identical row-by-row.
    evaluator_tfidf = ModelEvaluator(tfidf_matrix, y, feature_representation="tfidf")
    evaluator_bow = ModelEvaluator(bow_matrix, y, feature_representation="bow")
    
    # Model execution order (updated with KNN and RF)
    execution_plan = [
        (LogisticRegressionModel(), evaluator_tfidf),
        (LogisticRegressionModel(), evaluator_bow),
        (KNNModel(), evaluator_tfidf),
        (KNNModel(), evaluator_bow),
        (RandomForestModel(), evaluator_tfidf),
        (RandomForestModel(), evaluator_bow),
        (MLPModel(), evaluator_tfidf),
        (MLPModel(), evaluator_bow)
    ]
    
    all_results = []
    
    for model_instance, evaluator in execution_plan:
        print(f"\n--- Training {model_instance.name} with {evaluator.feature_representation} ---")
        try:
            result = evaluator.train_and_evaluate(model_instance)
            all_results.append(result)
        except Exception as e:
            print(f"Error training {model_instance.name}: {e}")
            
    # Compile Phase 5 Report
    print("\n=== Generating Phase 5 Report ===")
    report_path = REPORTS_DIR / "phase5_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=4)
        
    print(f"Phase 5 Complete. Results saved to {report_path} and tracking.csv")

if __name__ == "__main__":
    main()
