"""Corpus indexing and persistence for the BM25 retriever."""

from pathlib import Path

from tqdm import tqdm

from src.bm25 import BM25
from src.chunking import CorpusChunker
from src.tokenizer import simple_tokenizer
from src.models import Chunk, ChunkList


class Indexer:
    """Build and save the search index for a corpus.

    Chunks every supported file, tokenizes each chunk and builds a
    BM25 index from the tokens. The chunks and the index are saved
    side by side, linked only by their order: document N in the BM25
    index is chunk N in chunks.json.

    Attributes:
        path: Folder where the index and the chunks are saved.
        chunker: Chunks the corpus found under the input path.
    """
    def __init__(self, input_path: str = "data/raw",
                 output_path: str = "data/processed",
                 chunk_size: int = 2000) -> None:
        """Store the output folder and prepare the corpus chunker.

        Args:
            input_path: Root folder of the corpus to index.
            output_path: Folder to save the index and chunks into.
        """
        self.path = Path(output_path)
        self.chunker = CorpusChunker(input_path, chunk_size)

    def build(self) -> None:
        """Chunk, tokenize and index the corpus, then save the result.

        The chunks keep their original text; only the tokens go into
        BM25.
        """
        # --- Stage 1: cut every file into chunks ---
        chunks = self.chunker.collect_chunks()
        # --- Stage 2: tokenize each chunk's text, in chunk order ---
        token_list: list[list[str]] = []
        for chunk in tqdm(chunks, desc="Tokenizing", unit="Chunk"):
            token_list.append(simple_tokenizer(chunk.text))
        # --- Stage 3: build the BM25 index from the tokens ---
        bm25_obj = BM25()
        bm25_obj.index(token_list)
        # --- Stage 4: save the index and the chunks ---
        try:
            self.save_bm25(bm25_obj, self.path)
            self.save_chunks(chunks, self.path)
            print(f"Indexed {len(chunks)} chunks under {str(self.path)}")
        except OSError as err:
            print(f"[ERROR] Writing to file failed: {err}")

    def save_chunks(self, chunks: list[Chunk], output_dir: Path) -> None:
        """Save every chunk to output_dir/chunks.json.

        Args:
            chunks: The chunks, in the same order as the BM25 index.
            output_dir: The folder to save into (created if missing).

        Raises:
            OSError: If the folder or the file cannot be written.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        chunks_file = output_dir / "chunks.json"
        # --- Wrap the list in a model so it can be dumped in one go ---
        chunks_file.write_text(
            ChunkList(chunks=chunks).model_dump_json(indent=3),
            encoding="utf-8",
        )

    def save_bm25(self, retriever: BM25, output_dir: Path) -> None:
        """Save the BM25 index to output_dir/bm25/.

        Args:
            retriever: The BM25 object, already indexed.
            output_dir: The folder to save into (created if missing).

        Raises:
            OSError: If the index files cannot be written.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        retriever.save(output_dir)
