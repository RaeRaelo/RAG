from pathlib import Path

from src.models import ChunkList, MinimalSource
from src.tokenizer import simple_tokenizer
from src.bm25 import BM25


class Retriever:
    def __init__(self, processed_dir: str = "data/processed") -> None:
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
        min_sources: list[MinimalSource] = []
        if k <= 0 or not query.strip():
            return []
        tokenized_query = simple_tokenizer(query)
        for results in self.index.search(tokenized_query, k):
            result, scores = results
            min_sources.append(
                MinimalSource(**self.chunks[result].model_dump()))
        return min_sources
