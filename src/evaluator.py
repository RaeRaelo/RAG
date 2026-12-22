"""Dataset retrieval and answer evaluation utilities."""
from src.models import (MinimalSource, StudentSearchResults,
                        RagDataset, AnsweredQuestion)


def iou(a: MinimalSource, b: MinimalSource) -> float:
    intersection = (min(a.last_character_index, b.last_character_index) -
                    max(a.first_character_index, b.first_character_index))
    if intersection < 0:
        intersection = 0
    union = (max(a.last_character_index, b.last_character_index) -
             min(a.first_character_index, b.first_character_index))
    if union == 0:
        return 0.0
    return (intersection / union)


def is_found(reference: MinimalSource, 
             retrieved: list[MinimalSource], k: int) -> bool:
    for source in retrieved[:k]:
        if reference.file_path != source.file_path:
            continue
        if iou(reference, source) >= 0.05:
            return True
    return False


def question_recall(references: list[MinimalSource], 
                    retrieved: list[MinimalSource], k) -> float:
    correct: int = 0
    for reference in references:
        if is_found(reference, retrieved, k):
            correct += 1
    return correct / len(references)


def evaluate(results: StudentSearchResults,
             dataset: RagDataset, ks: list[int]) -> dict[int, float]:
    res_ids: dict[str, list[MinimalSource]] = {}
    for result in results.search_results:
        res_ids[result.question_id] = result.retrieved_sources
    scores: dict[int, float] = {}
    for k in ks:
        total = 0.0
        counted = 0
        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                continue
            if not question.sources:
                continue
            retrieved = res_ids.get(question.question_id, [])
            total += question_recall(question.sources, retrieved, k)
            counted += 1
        if counted == 0:
            scores[k] = 0
        else:
            scores[k] = total / counted
    return scores
