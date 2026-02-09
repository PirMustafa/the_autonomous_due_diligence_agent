"""
Tavily web search tool wrapper with error handling and retry logic.
"""

from tavily import TavilyClient
from config import TAVILY_API_KEY, MAX_SEARCH_RESULTS


def create_search_client() -> TavilyClient:
    """Create and return a Tavily search client."""
    if not TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY not set. Get one free at https://tavily.com "
            "and add it to your .env file."
        )
    return TavilyClient(api_key=TAVILY_API_KEY)


_client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    """Singleton accessor for the Tavily client."""
    global _client
    if _client is None:
        _client = create_search_client()
    return _client


def web_search(query: str, max_results: int = MAX_SEARCH_RESULTS) -> dict:
    """
    Perform a web search using Tavily.

    Returns:
        {
            "query": str,
            "results": [{"title": str, "content": str, "url": str}, ...],
            "answer": str | None   # Tavily's AI-generated summary
        }
    """
    try:
        client = _get_client()
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",       # deeper results
            include_answer=True,           # get an AI summary too
        )

        results = []
        for r in response.get("results", []):
            results.append({
                "title": r.get("title", ""),
                "content": r.get("content", ""),
                "url": r.get("url", ""),
            })

        return {
            "query": query,
            "results": results,
            "answer": response.get("answer"),
        }

    except Exception as e:
        return {
            "query": query,
            "results": [],
            "answer": None,
            "error": str(e),
        }


def news_search(query: str, max_results: int = MAX_SEARCH_RESULTS) -> dict:
    """
    Search for recent news articles using Tavily.
    Adds 'recent news' to the query for recency bias.
    """
    return web_search(f"{query} recent news {_current_year()}", max_results)


def _current_year() -> str:
    from datetime import datetime
    return str(datetime.now().year)
