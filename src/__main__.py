"""Entry point for running the RAG application package."""
import fire
from src.cli import RagCLI

if __name__ == "__main__":
    fire.Fire(RagCLI)