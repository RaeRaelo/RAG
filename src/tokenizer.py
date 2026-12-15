"""Text tokenization helpers for indexing and searching."""

import re


def simple_tokenizer(text: str) -> list[str]:
    """Split text into lowercase search tokens.

    Each word is kept whole, and code identifiers are also split
    into their parts (snake_case and CamelCase).

    Args:
        text: The text to tokenize.

    Returns:
        The list of tokens, in order of appearance.
    """
    result: list[str] = []
    # --- re.findall to find every alphanumeric word and underscores ---
    for word in re.findall(r"\w+", text):
        # Lowercase everything for simple tokenizing then append
        result.append(word.lower())
        # --- re.sub to turn CamelCase to snake_case for splitting ---
        marked = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", word)
        # List comprehension to cut the string into parts from the underscroes
        parts = [part for part in marked.split("_") if part]
        if len(parts) > 1:
            # Lowercase everything for snake case, then extend
            result.extend(part.lower() for part in parts)
    return result
