"""Pydantic models shared by RAG indexing, retrieval, and evaluation."""

from typing import List, DefaultDict
import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A location in the corpus: one file and a character range.

    This is the unit the grader checks. A retrieved source counts as
    correct when it is in the same file as a reference source and
    overlaps its range.

    Attributes:
        file_path: Path to the file, exactly as in the corpus
            (e.g. data/raw/vllm-0.10.1/docs/features/lora.md).
        first_character_index: Position of the first character.
        last_character_index: Position just after the last character
            (excluded, Python slice style).
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question with no answer yet, as found in the input datasets.

    Attributes:
        question_id: Unique id linking results back to the dataset.
            A random one is generated when none is given.
        question: The question text.
    """

    # --- Random UUID only when the input has no id of its own ---
    question_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer.

    This is the answer key: used by the evaluator and the moulinette
    to grade retrieval.

    Attributes:
        sources: The correct locations for this question.
        answer: The reference answer.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions, answered or not.

    Attributes:
        rag_questions: The questions. AnsweredQuestion is listed first
            so answered entries keep their sources and answer.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The retrieved sources for one question.

    Attributes:
        question_id: Id of the question, copied from the dataset.
        question: The question text.
        retrieved_sources: The top-k sources, best first.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The retrieved sources for one question, plus the model's answer.

    Attributes:
        answer: The answer generated from the retrieved sources.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset, scored by the moulinette.

    Attributes:
        search_results: One entry per question of the dataset.
        k: Number of sources requested per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset: search results with answers.

    Attributes:
        search_results: One entry per question, with its answer.
        k: Number of sources requested per question.
    """

    search_results: List[MinimalAnswer]
    k: int


class Chunk(MinimalSource):
    """A piece of a file: its location plus its original text.

    Internal to the system, never written to the graded output.
    Being a MinimalSource, it carries every location field itself.

    Attributes:
        text: The chunk's text, exactly as it appears in the file.
    """

    text: str


class ChunkList(BaseModel):
    """All chunks of the corpus, in the same order as the BM25 index.

    Wraps the list so it can be saved and loaded as one JSON file.

    Attributes:
        chunks: Every chunk; chunk N is document N in the index.
    """

    chunks: list[Chunk]


class BM25Data(BaseModel):
    """Serializable data required to save and restore a BM25 index.

    Attributes:
        k1: Saturation parameter for term frequency.
        b: Document-length normalization parameter.
        avgdl: Average number of tokens per indexed document.
        N: Number of documents in the corpus.
        doc_lengths: Number of tokens in each document.
        idf: Inverse document frequencies for indexed terms.
        inverted_index: Terms mapped to document IDs and term frequencies.
    """
    k1: float
    b: float
    avgdl: float

    N: int

    doc_lengths: list[int]

    idf: dict[str, float]
    inverted_index: DefaultDict[str, list[tuple[int, int]]]
