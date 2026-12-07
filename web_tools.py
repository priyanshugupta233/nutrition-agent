import os
import json
import urllib.request
from dotenv import load_dotenv

load_dotenv()


def search_web(query, max_results=3):
    """Search the live web with Tavily and return a short list of results."""
    body = json.dumps({
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as e:
        return [{"title": "Web search failed", "snippet": str(e), "url": ""}]
    return [
        {
            "title": r.get("title", ""),
            "snippet": r.get("content", ""),
            "url": r.get("url", ""),
        }
        for r in data.get("results", [])
    ]


def find_substitute(ingredient):
    """Look up common substitutes for an ingredient."""
    return search_web(f"best substitute for {ingredient} in Indian cooking")


if __name__ == "__main__":
    for item in find_substitute("cashews"):
        print("-", item["title"])
        print("  ", item["snippet"][:150])
        print("  ", item["url"])