import os
import requests
import logging

logger = logging.getLogger(__name__)

class NewsAPIClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("NEWS_API_KEY")
        if not self.api_key:
            logger.warning("No NEWS_API_KEY provided. News API will not function.")
        self.base_url = "https://newsapi.org/v2"
        
    def fetch_top_headlines(self, country='us', category='general', page_size=5):
        """Fetches top headlines from NewsAPI with robust error handling."""
        if not self.api_key:
            return {"status": "error", "message": "API Key missing."}
            
        url = f"{self.base_url}/top-headlines"
        params = {
            "apiKey": self.api_key,
            "country": country,
            "category": category,
            "pageSize": page_size
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get("status") != "ok":
                return {"status": "error", "message": data.get("message", "Unknown API error.")}
                
            articles = data.get("articles", [])
            if not articles:
                return {"status": "error", "message": "No articles found."}
                
            return {"status": "success", "articles": articles}
            
        except requests.exceptions.Timeout:
            return {"status": "error", "message": "Request to NewsAPI timed out."}
        except requests.exceptions.RequestException as e:
            return {"status": "error", "message": f"Network error: {str(e)}"}
        except ValueError:
            return {"status": "error", "message": "Malformed JSON response from NewsAPI."}
