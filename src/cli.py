"""Command-line interface for the RAG application."""
from pathlib import Path

from src.indexer import Indexer
from src.retriever import Retriever
from src.models import MinimalSource, RagDataset, StudentSearchResults
from src.io_utils import save_model, load_model
from src.evaluator import evaluate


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

    def search(self, query: str, k: int,
               processed_dir: str = "data/processed") -> list[MinimalSource]:
        try:
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Query cannot be empty and must be string")
            if not isinstance(k, int) or k <= 0:
                raise ValueError("k must but int and k > 0")
            m_retriever = Retriever(processed_dir)
            top_k = m_retriever.search(query, k)
        except (ValueError, OSError) as e:
            print(f"[Error] {e}")
            return []
        return top_k

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str,
                       processed_dir: str = "data/processed") -> None:
        try:
            if k <= 0:
                raise ValueError("k > 0")
            p_dataset_path = Path(dataset_path)
            p_save_dir = Path(save_directory)
            m_retriever = Retriever(processed_dir)
            unquestions = load_model(p_dataset_path, RagDataset)
            s_q = m_retriever.search_dataset(unquestions.rag_questions, k)
            output_path = p_save_dir / p_dataset_path.name
            save_model(s_q, output_path)
            print(f"[SUCCESS] {len(s_q.search_results)}"
                  f" Results saved in {output_path}")
        except (ValueError, OSError, TypeError) as e:
            print(f"[ERROR]: {e}")

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> dict[int, float]:
        try:
            results = load_model(Path(student_search_results_path),
                                 StudentSearchResults)
            dataset = load_model(Path(dataset_path), RagDataset)
            return evaluate(
                results=results,
                dataset=dataset,
                ks=list(range(1, results.k + 1)))
        except (ValueError, OSError, TypeError) as e:
            print(f"[ERROR]: {e}")
            return {}

