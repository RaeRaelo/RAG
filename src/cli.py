"""Command-line interface for the RAG application."""
from pathlib import Path

from src.indexer import Indexer
from src.retriever import Retriever
from src.models import MinimalSource, RagDataset
from src.io_utils import save_model, load_model


class RagCLI:
    def index(self, input_path: str = "data/raw",
              output_path: str = "data/processed",
              max_chunk_size: int = 2000) -> None:
        try:
            if (not isinstance(max_chunk_size, int) or
               isinstance(max_chunk_size, bool)):
                raise TypeError("max_chunk_size should be int")
            m_indexer = Indexer(input_path, output_path, max_chunk_size)
            m_indexer.build()
        except (ValueError, OSError, TypeError) as e:
            print(f"[ERROR] Error Indexing: {e}")

    def search(self, query: str, k: int) -> list[MinimalSource]:
        try:
            if not query.strip():
                raise ValueError("Query cannot be empty")
            if k <= 0:
                raise ValueError("k > 0")
            m_retriever = Retriever()
            top_k = m_retriever.search(query, k)
        except (ValueError) as e:
            print(f"[Error] {e}")
            return []
        return top_k

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str) -> None:
        try:
            p_dataset_path = Path(dataset_path)
            p_save_dir = Path(save_directory)
            if k <= 0:
                raise ValueError("k > 0")
            m_retriever = Retriever()
            unquestions = load_model(p_dataset_path, RagDataset)
            s_q = m_retriever.search_dataset(unquestions.rag_questions, k)
            output_path = p_save_dir / p_dataset_path.name
            save_model(s_q, output_path)
        except (ValueError, OSError, TypeError) as e:
            print(f"[ERROR]: {e}")
