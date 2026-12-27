"""Corpus file discovery and chunking for supported source formats."""

from pathlib import Path
from abc import ABC, abstractmethod

from langchain_text_splitters import (MarkdownTextSplitter, TextSplitter,
                                      PythonCodeTextSplitter)
from tqdm import tqdm

from src.models import Chunk


class Chunker(ABC):
    """Abstract base class for all chunkers.

    Holds the logic shared by every chunker: running the splitter,
    computing each chunk's position and checking it. Subclasses only
    implement get_splitter to pick the splitter suited to their file
    type.

    Attributes:
        chunk_size: Maximum width of a chunk, in characters.
    """
    def __init__(self, chunk_size: int) -> None:
        """Store the chunk size after checking its boundaries.

        Args:
            chunk_size: Maximum width of a chunk, in characters.

        Raises:
            ValueError: If chunk_size is not between 1 and 2000.
        """
        # --- Fail early: the moulinette rejects sources over 2000 ---
        if chunk_size > 2000 or chunk_size <= 0:
            raise ValueError("Chunk size invalid. (0 < x <= 2000)")
        self.chunk_size = chunk_size

    @abstractmethod
    def get_splitter(self) -> TextSplitter:
        """Return the configured LangChain splitter for this file type.

        The splitter must keep whitespace and record start indexes,
        otherwise chunking rejects every chunk it produces.

        Returns:
            A LangChain TextSplitter set to this chunker's size.
        """

    def chunking(self, text: str, path: str) -> list[Chunk]:
        """Cut a file's text into chunks with exact positions.

        Every chunk is checked: slicing the original text with its
        positions must give back exactly its text, and its width must
        stay within chunk_size. Chunks failing either check are
        dropped instead of being stored with wrong positions.

        Args:
            text: The full content of the file.
            path: The file's path, stored as-is in every chunk.

        Returns:
            The file's chunks, in order of appearance.
        """
        result: list[Chunk] = []
        # Empty files (like most __init__.py) have nothing to split
        if text == "":
            return result
        # --- Split into documents, which carry the start index ---
        splitter = self.get_splitter()
        docs = splitter.create_documents([text])
        for doc in docs:
            d_text = doc.page_content
            start = doc.metadata["start_index"]
            # End is excluded, Python slice style
            end = start + len(d_text)
            # --- Keep the chunk only if its positions are exact ---
            if text[start:end] == d_text and (end - start) <= self.chunk_size:
                result.append(Chunk(file_path=path,
                                    first_character_index=start,
                                    last_character_index=end, text=d_text))
        return result


class Markdown(Chunker):
    """Chunker for Markdown files.

    Splits at headings first, then code fences, paragraphs and lines,
    so chunks follow the structure of the documentation.
    """
    def get_splitter(self) -> MarkdownTextSplitter:
        """Return a Markdown-aware splitter.

        Returns:
            A MarkdownTextSplitter set to this chunker's size.
        """
        return MarkdownTextSplitter(
            chunk_size=self.chunk_size,
            # Overlap 10% of the chunk size for better context
            chunk_overlap=int(self.chunk_size * 0.15),
            # Needed to know where each chunk starts in the file
            add_start_index=True,
            # Stripping would make chunks differ from the original
            strip_whitespace=False
        )


class PythonCode(Chunker):
    """Chunker for Python source files.

    Splits before classes and functions first, then blank lines and
    lines, so a definition stays whole whenever it fits.
    """
    def get_splitter(self) -> PythonCodeTextSplitter:
        """Return a Python-aware splitter.

        Returns:
            A PythonCodeTextSplitter set to this chunker's size.
        """
        return PythonCodeTextSplitter(
            chunk_size=self.chunk_size,
            # Overlap 10% of the chunk size for better context
            chunk_overlap=int(self.chunk_size * 0.15),
            # Needed to know where each chunk starts in the file
            add_start_index=True,
            # Stripping would make chunks differ from the original
            strip_whitespace=False
        )


class CorpusChunker:
    """Chunk every supported file of a corpus.

    Finds the files, picks the right chunker for each one by its
    extension, and gathers all chunks into a single list.

    Attributes:
        path: Root folder of the corpus.
        chunkers: Maps each supported extension to its chunker.
    """

    def __init__(self, path: str, chunk_size: int = 2000) -> None:
        """Store the corpus path and create one chunker per type.

        Args:
            path: Root folder of the corpus.
            chunk_size: Maximum width of a chunk, in characters.

        Raises:
            ValueError: If chunk_size is not between 1 and 2000.
        """
        self.path = path
        # --- Created once here, so a bad size fails right away ---
        self.chunkers: dict[str, Chunker] = {".py": PythonCode(chunk_size),
                                             ".md": Markdown(chunk_size)}

    def find_files(self) -> list[Path]:
        """List every supported file in the corpus.

        Returns:
            The files' paths, sorted so every run sees the same order.
        """
        base_dir = Path(self.path)

        # --- One search per extension registered in chunkers ---
        return sorted([
            file for f in self.chunkers
            for file in base_dir.rglob(f"*{f}")
            if file.is_file()
        ])

    def get_chunker(self, file: Path) -> Chunker:
        """Return the chunker matching a file's extension.

        Args:
            file: The file to chunk.

        Returns:
            The chunker registered for that extension.

        Raises:
            ValueError: If no chunker handles that extension.
        """
        ext = file.suffix.lower()
        chunker_obj = self.chunkers.get(ext)
        if not chunker_obj:
            raise ValueError(f"No chunker registered for extension {ext}")
        return chunker_obj

    def collect_chunks(self) -> list[Chunk]:
        """Chunk every supported file of the corpus.

        Files that cannot be read are reported and skipped, so one bad
        file never stops the whole run.

        Returns:
            Every chunk of every file, in file order.
        """
        chunks: list[Chunk] = []
        for file in tqdm(self.find_files(), desc="Chunking", unit="file"):
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                tqdm.write(f"[ERROR READING PATH]: {file.absolute()}")
                continue
            temp_chunker = self.get_chunker(file)
            chunks.extend(temp_chunker.chunking(text, str(file)))
        return chunks
