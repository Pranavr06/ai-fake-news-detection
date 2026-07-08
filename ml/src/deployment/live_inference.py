import os
import sys
import time
import pandas as pd
from datetime import datetime

# Force UTF-8 output for emojis on Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure src is in the path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.deployment.news_api import NewsAPIClient
from src.deployment.inference import InferenceEngine

def run_live_inference():
    print("=== Phase 7: Live Inference Module ===")
    
    # 1. Initialize API Client
    api_key = os.environ.get("NEWS_API_KEY")
    news_client = NewsAPIClient(api_key=api_key)
    
    print("Fetching top headlines from NewsAPI...")
    news_response = news_client.fetch_top_headlines(country='us', page_size=5)
    
    if news_response["status"] == "error":
        print(f"Error fetching news: {news_response['message']}")
        print("Falling back to a local sample text for demonstration.")
        articles = [{
            "title": "NASA discovers new habitable exoplanet in the Andromeda galaxy",
            "source": {"name": "Science Daily"},
            "publishedAt": datetime.now().isoformat()
        }]
    else:
        articles = news_response["articles"]
        
    # 2. Initialize Inference Engine
    print("\nLoading Inference Engine (Model & Vectorizer)...")
    engine = InferenceEngine()
    
    # 3. Process Articles
    print("\n--- Live Analysis Results ---\n")
    
    history_records = []
    
    for article in articles:
        text_to_analyze = article.get("title", "") + ". " + article.get("description", "")
        if not text_to_analyze.strip(". "):
            continue
            
        start_time = time.time()
        result = engine.predict_text(text_to_analyze)
        process_time = time.time() - start_time
        
        # Formatting exactly as requested
        icon = "✅" if result["prediction"] == "REAL NEWS" else "❌"
        confidence_str = f"{result['confidence']*100:.2f}%" if result['confidence'] > 0 else "N/A"
        keywords_str = ", ".join(result["top_keywords"]) if result["top_keywords"] else "None"
        
        print("Headline:")
        print(article.get('title'))
        print("\nPrediction:")
        print(f"{result['prediction']} {icon}")
        print(f"\nConfidence:\n{confidence_str}")
        print(f"\nModel:\n{result['model_used']}")
        print(f"\nSource:\n{article.get('source', {}).get('name', 'Unknown')}")
        print(f"\nPublished:\n{article.get('publishedAt', 'Unknown')}")
        print(f"\nProcessing Time:\n{process_time:.4f} seconds")
        print(f"\nTop Keywords:\n{keywords_str}")
        print("-" * 50 + "\n")
        
        # Save to history
        history_records.append({
            "timestamp": datetime.now().isoformat(),
            "headline": article.get('title'),
            "source": article.get('source', {}).get('name', 'Unknown'),
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "model_used": result["model_used"],
            "processing_time_sec": process_time,
            "top_keywords": keywords_str
        })
        
    # 4. Save Batch to CSV
    if history_records:
        df = pd.DataFrame(history_records)
        os.makedirs(os.path.join(os.path.dirname(__file__), '../../outputs/live_predictions'), exist_ok=True)
        filename = f"../../outputs/live_predictions/batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.abspath(os.path.join(os.path.dirname(__file__), filename))
        df.to_csv(filepath, index=False)
        print(f"Batch inference saved to: {filepath}")

if __name__ == "__main__":
    run_live_inference()
