"""BM25 indexing and retrieval for an already-tokenized document corpus."""

import math
from pathlib import Path

from tqdm import tqdm
from collections import defaultdict, Counter

from src.models import BM25Data


class BM25:
    """Custom implementation of BM25.

    The corpus must be supplied in already-tokenized form. The resulting
    inverted index supports BM25 TF-IDF scoring and can be saved for later
    retrieval.

    Attributes:
        k1: Saturation parameter for term frequency.
        b: Parameter controlling document-length normalization.
        doc_lengths: Number of tokens in each indexed document.
        avgdl: Average number of tokens per indexed document.
        doc_freq: Number of documents containing each term.
        inverted_index: Terms mapped to document IDs and term frequencies.
        N: Number of documents in the corpus.
        idf: Inverse document frequencies for indexed terms.
    """
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        """Initialize an empty BM25 index.

        Args:
            k1: Saturation parameter for term frequency. Higher values reduce
                the effect of repeated occurrences within a document.
            b: Document-length normalization parameter between zero and one.
        """
        # Saturation knob to avoid repetition
        self.k1 = k1
        # Length Normalization knob
        self.b = b
        self.doc_lengths: list[int] = []
        self.avgdl: float = 0
        self.doc_freq: defaultdict[str, int] = defaultdict(int)
        self.inverted_index: defaultdict[
            str, list[tuple[int, int]]
        ] = defaultdict(list)
        self.N: int = 0
        self.idf: dict[str, float] = {}

    def index(self, corpus_tokens: list[list[str]]) -> None:
        """Build the BM25 index in memory from a list of documents.

        Args:
            corpus_tokens: The corpus in document order, with each document
                represented by a list of tokens.

        Raises:
            ValueError: If the corpus is empty or contains no tokens.
        """
        for doc_id, tokens in tqdm(enumerate(corpus_tokens),
                                   desc="Unpacking Corpus...",
                                   total=len(corpus_tokens)):
            self.doc_lengths.append(len(tokens))

            # Count term frequencies in this document
            term_freq = Counter(tokens)

            for term, tf in term_freq.items():
                self.doc_freq[term] += 1
                self.inverted_index[term].append((doc_id, tf))

        self.N = len(corpus_tokens)
        if self.N == 0 or sum(self.doc_lengths) == 0:
            raise ValueError("[ERROR] Nothing to index")
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths)

        for term, freq in tqdm(self.doc_freq.items(),
                               desc="Filling idf dict..."):
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)

    def search(self, query_terms: list[str],
               top_k: int = 5) -> list[tuple[int, float]]:
        """Score every chunk sharing a word with the query.

        Args:
            query_terms: The query, already tokenized.
            top_k: How many results to return.

        Returns:
            Up to top_k (chunk position, score) pairs, best first.
        """
        if top_k <= 0 or not query_terms:
            return []
        scores: defaultdict[int, float] = defaultdict(float)

        for term in query_terms:
            # Unknown word: no chunk has it, and reading a missing key
            # of a defaultdict would create an empty entry
            if term not in self.idf:
                continue
            idf = self.idf[term]
            # --- Only the chunks that contain this word ---
            for doc_id, tf in self.inverted_index[term]:
                doc_len = self.doc_lengths[doc_id]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * (doc_len / self.avgdl)
                )
                scores[doc_id] += idf * (numerator / denominator)

        # --- Best scores first, keep the top_k ---
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def save(self, output_dir: Path) -> None:
        """Save the indexed data to disk for later retrieval.

        Args:
            output_dir: Directory where ``bm25.json`` will be written.

        Raises:
            OSError: If the index file cannot be written.
        """
        data_model = BM25Data(k1=self.k1, b=self.b, avgdl=self.avgdl,
                              N=self.N, doc_lengths=self.doc_lengths,
                              idf=self.idf, inverted_index=self.inverted_index)
        with open(output_dir / "bm25.json", "w", encoding="utf-8") as f:
            f.write(data_model.model_dump_json(indent=2))

    @classmethod
    def load(cls, input_dir: Path) -> "BM25":
        """Load a BM25 index from a JSON file on disk.

        Args:
            input_dir: Path to the saved ``bm25.json`` file.

        Returns:
            A BM25 instance initialized with the saved index data.

        Raises:
            OSError: If the saved index file cannot be read.
            ValueError: If the saved JSON is invalid or cannot be validated.
        """
        bm25_file = input_dir
        saved_data = BM25Data.model_validate_json(
            bm25_file.read_text(encoding="utf-8"))
        bm25 = cls(saved_data.k1, saved_data.b)
        bm25.doc_lengths = saved_data.doc_lengths
        bm25.avgdl = saved_data.avgdl
        bm25.N = saved_data.N
        bm25.idf = saved_data.idf
        bm25.inverted_index = saved_data.inverted_index
        return bm25
