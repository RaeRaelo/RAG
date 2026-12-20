"""Loading and searching the persisted BM25 retrieval index."""

from pathlib import Path

from src.models import (ChunkList, MinimalSource, MinimalSearchResults,
                        StudentSearchResults, UnansweredQuestion)
from src.tokenizer import simple_tokenizer
from src.bm25 import BM25

from tqdm import tqdm


class Retriever:
    """Load processed chunks and retrieve their most relevant BM25 matches.

    Attributes:
        chunks: Corpus chunks indexed in the same order as the BM25 documents.
        index: Loaded BM25 index used to score tokenized queries.
    """
    def __init__(self, processed_dir: str = "data/processed") -> None:
        """Load the persisted chunk list and BM25 index.

        Args:
            processed_dir: Directory containing ``chunks.json`` and
                ``bm25.json``.

        Raises:
            FileNotFoundError: If the directory is missing or the persisted
                data is invalid.
        """
        try:
            chunk_path = (Path(processed_dir) / "chunks.json").read_text(
                encoding="utf-8")
            c_list = ChunkList.model_validate_json(chunk_path)
            self.chunks = c_list.chunks
            self.index = BM25.load(Path(processed_dir) / "bm25.json")
        except (OSError, ValueError) as e:
            raise FileNotFoundError(
                f"[ERROR] No valid index found: {e}") from e

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Retrieve the top matching corpus sources for a query.

        Args:
            query: Natural-language text to tokenize and search.
            k: Maximum number of sources to return.

        Returns:
            Matching sources ordered from highest to lowest relevance.
        """
        min_sources: list[MinimalSource] = []
        if k <= 0 or not query.strip():
            return []
        tokenized_query = simple_tokenizer(query)
        for position, scores in self.index.search(tokenized_query, k):
            min_sources.append(
                MinimalSource(**self.chunks[position].model_dump()))
        return min_sources

    def search_dataset(self, queries: list[UnansweredQuestion],
                       k: int) -> StudentSearchResults:
        if not queries:
            raise ValueError("[ERROR] Unanswered Question list is empty")
        answered_q: list[MinimalSearchResults] = []
        for query in tqdm(queries, desc="Searching Dataset", unit="question"):
            answered_q.append(
                MinimalSearchResults(
                    retrieved_sources=self.search(query.question, k),
                    question=query.question,
                    question_id=query.question_id,
                )
            )
        return StudentSearchResults(search_results=answered_q, k=k)
