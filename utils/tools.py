from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    import posthog
except ImportError:  # pragma: no cover
    posthog = None

if posthog is not None:
    posthog.disabled = True
    posthog.capture = lambda *args, **kwargs: None

try:
    import chromadb
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError("chromadb is required for the vector database workflow.") from exc

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError("openai is required to generate embeddings.") from exc

try:
    from tavily import TavilyClient
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError("tavily-python is required for web search fallback.") from exc


REQUIRED_FIELDS = ("title", "description", "platform", "publisher")


def _resolve_field(record: Dict[str, Any], *candidate_names: str) -> Any:
    for candidate in candidate_names:
        if candidate in record:
            return record[candidate]
    normalized = {str(key).lower(): value for key, value in record.items()}
    for candidate in candidate_names:
        value = normalized.get(str(candidate).lower())
        if value is not None:
            return value
    return None


def _normalize_platforms(platform_value: Any) -> str:
    if platform_value is None:
        return "Unknown"
    if isinstance(platform_value, str):
        result = [part.strip() for part in platform_value.split(",") if part.strip()]
        return ", ".join(result) if result else "Unknown"
    if isinstance(platform_value, Iterable) and not isinstance(platform_value, (str, bytes)):
        values = [str(item).strip() for item in platform_value if str(item).strip()]
        return ", ".join(values) if values else "Unknown"
    return str(platform_value).strip() or "Unknown"


def validate_game_record(record: Dict[str, Any], source_name: str = "unknown") -> Dict[str, Any]:
    """Normalize and validate a single game JSON entry from either schema version."""
    if not isinstance(record, dict):
        raise ValueError(f"Game record in {source_name} is not a JSON object.")

    title = _resolve_field(record, "title", "Title", "name", "Name")
    description = _resolve_field(record, "description", "Description")
    platform = _resolve_field(record, "platform", "Platform")
    publisher = _resolve_field(record, "publisher", "Publisher")
    release_year = _resolve_field(record, "YearOfRelease", "yearOfRelease", "year")

    missing = []
    for field_name, value in {"title": title, "description": description, "platform": platform, "publisher": publisher}.items():
        if value in (None, ""):
            missing.append(field_name)
    if missing:
        raise ValueError(f"Game record in {source_name} is missing required fields: {missing}")

    normalized_description = str(description).strip()
    if release_year not in (None, ""):
        try:
            year_value = int(release_year)
            normalized_description = f"{normalized_description} Released in {year_value}."
        except (TypeError, ValueError):
            normalized_description = f"{normalized_description} Released in {release_year}."

    return {
        "title": str(title).strip(),
        "description": normalized_description,
        "platform": _normalize_platforms(platform),
        "publisher": str(publisher).strip(),
        "release_year": release_year,
    }


def load_games_from_json(data_dir: str | os.PathLike[str]) -> List[Dict[str, Any]]:
    """Load all JSON files in a folder and validate them."""
    base_dir = Path(data_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {base_dir}")

    records: List[Dict[str, Any]] = []
    for file_path in sorted(base_dir.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            for item in payload:
                records.append(validate_game_record(item, file_path.name))
        elif isinstance(payload, dict):
            records.append(validate_game_record(payload, file_path.name))
        else:
            raise ValueError(f"Unsupported JSON payload in {file_path.name}: expected dict or list.")
    return records


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing from the environment.")
    return OpenAI(api_key=api_key, base_url=base_url or None)


def get_embedding(text: str) -> List[float]:
    client = get_openai_client()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding


def initialize_collection(
    persist_directory: str | os.PathLike[str] = "db_games",
    collection_name: str = "videogames",
):
    """Create or recreate a persistent ChromaDB collection for explicit OpenAI embeddings."""
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(persist_path),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    try:
        client.get_collection(name=collection_name)
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    return client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned or "game"


def add_games_to_collection(collection, games: Iterable[Dict[str, Any]]) -> None:
    """Insert game documents and metadata into a Chroma collection without re-adding duplicates."""
    documents: List[str] = []
    metadatas: List[Dict[str, str]] = []
    ids: List[str] = []
    embeddings: List[List[float]] = []

    existing = collection.get(include=[])
    existing_ids = set(existing.get("ids", []))

    for game in games:
        game_id = _slugify(game["title"])
        if game_id in existing_ids:
            continue

        documents.append(game["description"])
        embeddings.append(get_embedding(game["description"]))
        metadatas.append(
            {
                "title": game["title"],
                "platform": game["platform"],
                "publisher": game["publisher"],
                "release_year": str(game.get("release_year", "")),
            }
        )
        ids.append(game_id)

    if not documents:
        return

    collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)


def retrieve_game_info(query: str, collection, n_results: int = 3) -> List[Dict[str, Any]]:
    """Query the local Chroma collection and return matched game metadata."""
    if not query or not str(query).strip():
        raise ValueError("Query cannot be empty.")

    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    matches: List[Dict[str, Any]] = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index in range(len(ids)):
        metadata = metadatas[index] if index < len(metadatas) else {}
        matches.append(
            {
                "id": ids[index],
                "title": metadata.get("title", "Unknown title"),
                "platform": metadata.get("platform", "Unknown"),
                "publisher": metadata.get("publisher", "Unknown"),
                "release_year": metadata.get("release_year") or extract_year_from_text(docs[index]) if index < len(docs) else None,
                "document": docs[index] if index < len(docs) else "",
                "distance": float(distances[index]) if index < len(distances) else 1.0,
            }
        )
    return matches


def evaluate_results(results: List[Dict[str, Any]], query: Optional[str] = None) -> Dict[str, Any]:
    """Check whether local retrieval is strong enough to answer a query."""
    if not results:
        return {
            "is_sufficient": False,
            "score": 0.0,
            "reason": "There were no relevant results in the local game database.",
            "source": "internal",
        }

    best_match = results[0]
    distance = float(best_match.get("distance", 1.0))
    score = max(0.0, 1.0 - distance)

    if query:
        query_lower = query.lower()
        best_text = f"{best_match.get('title', '')} {best_match.get('document', '')}".lower()
        if score >= 0.45 or query_lower in best_text:
            return {
                "is_sufficient": True,
                "score": round(score, 3),
                "reason": "The local database produced a strong, relevant match.",
                "source": "internal",
            }

    return {
        "is_sufficient": False,
        "score": round(score, 3),
        "reason": "The retrieved results do not provide enough confidence for a direct answer.",
        "source": "internal",
    }


def web_search(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Run a Tavily search when the local collection cannot answer confidently."""
    if not query or not str(query).strip():
        raise ValueError("Search query cannot be empty.")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing from the environment.")

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, search_depth="basic", max_results=max_results)
    results = response.get("results", []) if isinstance(response, dict) else []

    formatted: List[Dict[str, Any]] = []
    for item in results:
        formatted.append(
            {
                "title": item.get("title", "Untitled result"),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
            }
        )
    return formatted


def extract_year_from_text(text: str) -> Optional[str]:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", text or "")
    return match.group(1) if match else None
