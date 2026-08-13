from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .tools import (
    evaluate_results,
    extract_year_from_text,
    initialize_collection,
    retrieve_game_info,
    web_search,
)


class GameAgent:
    """Stateful videogame assistant with memory and tool fallback."""

    def __init__(self, collection=None, persist_directory: str = "db_games"):
        self.collection = collection or initialize_collection(persist_directory=persist_directory)
        self.history: List[Dict[str, Any]] = []

    def _summarize_internal_answer(self, query: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not results:
            return {
                "answer": "I could not find a relevant match in the local database.",
                "citations": [],
            }

        best = results[0]
        question = query.lower()
        answer_parts: List[str] = []

        if "publisher" in question or "published" in question:
            answer_parts.append(f"{best['title']} was published by {best['publisher']}.")
        elif "platform" in question or "platforms" in question or "support" in question:
            answer_parts.append(f"{best['title']} supports {best['platform']}.")
        elif "release" in question or "released" in question:
            year = best.get("release_year") or extract_year_from_text(best.get("document", "")) or extract_year_from_text(best.get("title", ""))
            if year:
                answer_parts.append(f"{best['title']} was released in {year}.")
            else:
                answer_parts.append(f"I found {best['title']} in the local database, but the exact release year is not recorded there.")
        else:
            answer_parts.append(f"Based on the local database, {best['title']} is associated with {best['publisher']} and is available on {best['platform']}.")

        citations = [{
            "title": best.get("title", "Unknown title"),
            "publisher": best.get("publisher", "Unknown"),
            "platform": best.get("platform", "Unknown"),
            "source": "internal",
        }]

        return {"answer": " ".join(answer_parts), "citations": citations}

    def _summarize_web_answer(self, query: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not results:
            return {
                "answer": "I could not verify the answer with a web search.",
                "citations": [],
            }

        first = results[0]
        answer = first.get("content", "No content was returned by the search result.")
        citations = [{
            "title": first.get("title", "Web result"),
            "url": first.get("url", ""),
            "source": "web",
        }]
        return {"answer": answer, "citations": citations}

    def answer(self, query: str) -> Dict[str, Any]:
        """Answer a user question with local retrieval, then a Tavily fallback if needed."""
        if not query or not str(query).strip():
            raise ValueError("Query cannot be empty.")

        local_results = retrieve_game_info(query, self.collection)
        evaluation = evaluate_results(local_results, query)
        response: Dict[str, Any]

        if evaluation["is_sufficient"]:
            summary = self._summarize_internal_answer(query, local_results)
            tool_used = "retrieve_game_info"
            source = "internal"
            reasoning = evaluation["reason"]
        else:
            external_results = web_search(query, max_results=3)
            summary = self._summarize_web_answer(query, external_results)
            tool_used = "web_search"
            source = "web"
            reasoning = "The local database lacked enough confidence, so I used a web search fallback."

        response = {
            "question": query,
            "reasoning": reasoning,
            "tool_used": tool_used,
            "source": source,
            "answer": summary["answer"],
            "citations": summary["citations"],
        }

        self.history.append({
            "question": query,
            "response": response,
            "internal_results": local_results,
        })
        return response
