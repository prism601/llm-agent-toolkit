"""Web search tool implementation."""

import logging
from typing import Any, Dict, List, Optional

from llm_agent_toolkit.tools.base import BaseTool

logger = logging.getLogger(__name__)


class WebSearch(BaseTool):
    """Tool for searching the web."""

    name = "web_search"
    description = "Search the web for information. Useful for finding current information, facts, news, and general knowledge."
    parameters = {
        "query": {
            "type": "string",
            "description": "The search query",
            "required": True,
        },
        "num_results": {
            "type": "integer",
            "description": "Number of results to return (default: 5)",
            "required": False,
        },
    }

    def __init__(
        self,
        provider: str = "duckduckgo",
        max_results: int = 5,
        timeout: int = 10,
        **kwargs: Any,
    ):
        """
        Initialize web search tool.

        Args:
            provider: Search provider (duckduckgo, searxng)
            max_results: Maximum number of results
            timeout: Request timeout in seconds
        """
        super().__init__(**kwargs)
        self.provider = provider
        self.max_results = max_results
        self.timeout = timeout

    def _run(self, query: str, num_results: Optional[int] = None, **kwargs: Any) -> str:
        """
        Execute web search.

        Args:
            query: Search query
            num_results: Number of results to return

        Returns:
            Formatted search results
        """
        num_results = num_results or self.max_results

        if self.provider == "duckduckgo":
            return self._search_duckduckgo(query, num_results)
        else:
            raise ValueError(f"Unsupported search provider: {self.provider}")

    def _search_duckduckgo(self, query: str, num_results: int) -> str:
        """Search using DuckDuckGo."""
        try:
            from duckduckgo_search import DDGS

            results = []
            with DDGS() as ddgs:
                search_results = ddgs.text(query, max_results=num_results)

                for i, result in enumerate(search_results, 1):
                    title = result.get("title", "No title")
                    body = result.get("body", "No description")
                    url = result.get("href", "")

                    results.append(f"{i}. {title}\n   {body}\n   URL: {url}")

            if not results:
                return f"No results found for query: {query}"

            return "\n\n".join(results)

        except ImportError:
            return (
                "DuckDuckGo search requires 'duckduckgo-search' package. "
                "Install it with: pip install duckduckgo-search"
            )
        except Exception as e:
            logger.exception("DuckDuckGo search failed")
            return f"Search failed: {str(e)}"

    def _search_with_requests(self, query: str, num_results: int) -> str:
        """Fallback search using requests (simple scraping)."""
        import urllib.parse

        try:
            import requests
            from bs4 import BeautifulSoup

            # Use a simple search endpoint
            encoded_query = urllib.parse.quote(query)
            url = f"https://html.duckduckgo.com/html/?q={encoded_query}"

            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }

            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            results = []

            for i, result in enumerate(soup.find_all("div", class_="result"), 1):
                if i > num_results:
                    break

                title_elem = result.find("a", class_="result__a")
                snippet_elem = result.find("a", class_="result__snippet")

                if title_elem:
                    title = title_elem.get_text(strip=True)
                    url = title_elem.get("href", "")
                    snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""

                    results.append(f"{i}. {title}\n   {snippet}\n   URL: {url}")

            if not results:
                return f"No results found for query: {query}"

            return "\n\n".join(results)

        except ImportError:
            return "Web search requires 'requests' and 'beautifulsoup4' packages."
        except Exception as e:
            logger.exception("Web search failed")
            return f"Search failed: {str(e)}"
