import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import EXPERIMENTS_DIR, FIGURES_DIR

def run_visualizations():
    print("=== Phase 6: Model Evaluation Visualizations ===")
    tracking_path = EXPERIMENTS_DIR / "tracking.csv"
    if not tracking_path.exists():
        print(f"Error: Could not find {tracking_path}")
        return

    df = pd.read_csv(tracking_path)
    
    # Remove duplicate runs (keep last)
    df = df.drop_duplicates(subset=['Model Name', 'Feature Representation'], keep='last').reset_index(drop=True)
    
    # Create combined identifier
    df['model_config'] = df['Model Name'] + " (" + df['Feature Representation'] + ")"
    
    # 1. Performance Metrics Bar Chart
    plt.figure(figsize=(12, 6))
    melted_df = df.melt(id_vars=['model_config'], value_vars=['Accuracy', 'F1 Score', 'ROC-AUC'], 
                        var_name='Metric', value_name='Score')
    sns.barplot(data=melted_df, x='Score', y='model_config', hue='Metric', palette='viridis')
    plt.title('Model Performance Comparison')
    plt.xlabel('Score')
    plt.ylabel('Model Configuration')
    plt.xlim(0.8, 1.0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "performance_comparison.png")
    plt.close()
    
    # 2. Accuracy vs Prediction Time Scatter Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Prediction Time (s)', y='Accuracy', hue='Model Name', style='Feature Representation', s=100, palette='Set1')
    
    # Annotate points
    for i in range(df.shape[0]):
        plt.text(df['Prediction Time (s)'][i] + 0.01, df['Accuracy'][i], 
                 df['model_config'][i], horizontalalignment='left', size='small', color='black', weight='semibold')
                 
    # Use log scale for prediction time if range is large (like KNN vs LR)
    if df['Prediction Time (s)'].max() > 1:
        plt.xscale('log')
        plt.xlabel('Prediction Time (seconds) - Log Scale')
    else:
        plt.xlabel('Prediction Time (seconds)')
        
    plt.ylabel('Accuracy')
    plt.title('Trade-off: Accuracy vs Prediction Time (Lower Time is Better)')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "accuracy_vs_time.png")
    plt.close()

    print(f"Visualizations saved successfully to {FIGURES_DIR}")

if __name__ == "__main__":
    run_visualizations()

