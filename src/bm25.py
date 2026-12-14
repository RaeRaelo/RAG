import math
from pathlib import Path

from tqdm import tqdm
from collections import defaultdict, Counter

from src.models import BM25Data


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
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
        """Build the BM25 index in memory from a list of documents."""
        for doc_id, tokens in tqdm(enumerate(corpus_tokens),
                                   desc="Unpacking Corpus..."):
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

        for term in tqdm(query_terms, desc="Searching index..."):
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

    def save(self, output_dir: str) -> None:
        """Method that saves indexed info on the hardrive
        for later retrieval"""
        data_model = BM25Data(k1=self.k1, b=self.b, avgdl=self.avgdl,
                              N=self.N, doc_lengths=self.doc_lengths,
                              idf=self.idf, inverted_index=self.inverted_index)
        data_model.model_dump_json()
        with open(Path(output_dir) / "bm25.json", "w", encoding="utf-8") as f:
            f.write(data_model.model_dump_json())

    def load(self, input_dir: str) -> None:
        saved_data = BM25Data.model_validate_json(Path
                                                  (input_dir + "/bm25.json"
                                                   ).read_text())
        self.k1 = saved_data.k1
        self.b = saved_data.b
        self.avgdl = saved_data.avgdl
        self.N = saved_data.N
        self.doc_lengths = saved_data.doc_lengths
        self.idf = saved_data.idf
        self.inverted_index = saved_data.inverted_index
        print("[SUCCESS] - Data has been loaded!")
