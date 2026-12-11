import bm25s
from pathlib import Path

from src.models import ChunkList, MinimalSource
from src.tokenizer import simple_tokenizer


class Retriever:
    def __init__(self, processed_dir: str) -> None:
        try:
            chunk_path = (Path(processed_dir) / "chunks.json").read_text(
                encoding="utf-8")
            c_list = ChunkList.model_validate_json(chunk_path)
            self.chunks = c_list.chunks
            self.index = bm25s.BM25.load(processed_dir + "/bm25")
        except (OSError, ValueError) as e:
            raise FileNotFoundError(
                f"[ERROR] No valid index found: {e}") from e

    def search(self, query: str, k: int) -> list[MinimalSource]:
        min_sources: list[MinimalSource] = []
        if k <= 0 or not query.strip():
            return []
        tokenized_query = simple_tokenizer(query)
        wrapped_tokens = [tokenized_query]
        results, scores = self.index.retrieve(wrapped_tokens,
                                              k=min(k, len(self.chunks)),
                                              show_progress=True)
        for result in results[0]:
            min_sources.append(
                MinimalSource(**self.chunks[result].model_dump()))
        return min_sources
