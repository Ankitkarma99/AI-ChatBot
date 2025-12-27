import os
from serpapi import GoogleSearch
from dotenv import load_dotenv

# Load API Key
load_dotenv()
_SERP_KEY = os.getenv("SERPAPI_API_KEY")


def ws(query: str):
    """
    Search Google Shopping for a product name.
    Returns top 5 results as list of dictionaries.
    """

    if not _SERP_KEY:
        return "API Key Missing: SERPAPI_API_KEY not set."

    params = {
        "engine": "google_shopping",
        "q": query,
        "api_key": _SERP_KEY,
    }

    try:
        result = GoogleSearch(params).get_dict()
        items = result.get("shopping_results", [])
        return items[:5] if items else "No products found."

    except Exception:
        return "Failed to fetch product data. Check internet/API key."
