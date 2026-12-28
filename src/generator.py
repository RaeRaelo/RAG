"""Answer-generation utilities for retrieved RAG sources."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from src.models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_MESSAGE = ("You are an assistant that answers questions about vLLM. "
                  "The context consists of excerpts from the vLLM source "
                  "code and documentation. "
                  "Answer the question using only these excerpts. "
                  "Do not use knowledge from outside the excerpts. "
                  "When the excerpts show an exact name, "
                  "flag or value, quote it exactly. "
                  "Answer concisely but completely. "
                  "When the answer is a command, "
                  "a code snippet or a configuration, give it in full. "
                  "If none of the excerpts contain the answer, "
                  "say that you could not find it in the provided sources.")
FINAL_REMINDER = ("Answer using only the excerpts above. "
                  "If they do not contain the answer, say so.")
NO_CONTEXT_ANSWER = ("I could not find relevant information in the "
                     "indexed sources to answer this question.")


class Generator:
    """Answer questions with Qwen, grounded in retrieved excerpts.

    Attributes:
        device: Where the model runs ("cuda", "mps" or "cpu").
        tokenizer: Qwen's own tokenizer.
        model: The loaded language model.
        max_context_tokens: Token budget for the excerpts in a prompt.
        max_new_tokens: Maximum length of a generated answer, in tokens.
    """

    def __init__(self, model_name: str = MODEL_NAME,
                 max_context_tokens: int = 3000,
                 max_new_tokens: int = 256) -> None:
        """Load the tokenizer and model once, on the best device.

        Args:
            model_name: Hugging Face name of the model to load.
            max_context_tokens: Token budget for the excerpts.
            max_new_tokens: Maximum length of an answer, in tokens.
        """
        self.device = self.pick_device()
        dtype = torch.float32 if self.device == "cpu" else "auto"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=self.device,
        )
        self.model.eval()
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        print(f"Model loaded on {self.model.device} ({self.model.dtype})")

    def pick_device(self) -> str:
        """Return the fastest device PyTorch can use on this machine.

        Returns:
            "cuda" for an NVIDIA GPU, "mps" for an Apple GPU, else "cpu".
        """
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def generate(self, question: str,
                 context: list[tuple[str, str]]) -> str:
        """Answer a question using only the given excerpts.

        Args:
            question: The user's question.
            context: (file path, text) pairs, best first.

        Returns:
            The model's answer, or NO_CONTEXT_ANSWER when no excerpt
            is usable.

        Raises:
            TypeError: If the tokenizer does not return a single string.
        """
        parts = self.build_context_blocks(context)
        if not parts:
            return NO_CONTEXT_ANSWER
        user_message = "\n\n".join([
            "Context:",
            "\n\n".join(parts),
            f"Question:\n{question}",
            FINAL_REMINDER,
        ])
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_message},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer([prompt_text],
                                return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(  # type: ignore[operator]
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        prompt_length = len(inputs.input_ids[0])
        output_ids = generated_ids[0][prompt_length:].tolist()
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        if not isinstance(content, str):
            raise TypeError("Expected a single decoded answer")
        return content.strip()

    def build_context_blocks(
            self, context: list[tuple[str, str]]) -> list[str]:
        """Format the retrieved chunks that fit in the token budget.

        Empty chunks (from missing files) are dropped first, so the
        numbering has no gaps. The rest are kept in retrieval order,
        best first, until the next one would go over the budget. The
        first chunk is always kept, so a small budget never throws away
        everything retrieval found.

        Args:
            context: (file path, text) pairs, best first.

        Returns:
            The formatted blocks, ready to be joined into the prompt.
        """
        usable = [(path, text) for path, text in context if text.strip()]
        blocks: list[str] = []
        used_tokens = 0
        for number, (path, text) in enumerate(usable, start=1):
            block = f"[{number}] {path}\n{text}"
            block_tokens = len(self.tokenizer.encode(block))
            over_budget = used_tokens + block_tokens > self.max_context_tokens
            if blocks and over_budget:
                break
            blocks.append(block)
            used_tokens += block_tokens
        return blocks


class SourceLoader:
    """Turn source locations back into text, reading each file once.

    Attributes:
        cache: Maps each file path already read to its full text.
    """

    def __init__(self) -> None:
        """Start with an empty cache."""
        self.cache: dict[str, str] = {}

    def read_file(self, file_path: str) -> str:
        """Return a file's text, from the cache after the first read.

        Args:
            file_path: Path of the file, relative to the project root.

        Returns:
            The file's text, or "" if it cannot be read.
        """
        if file_path not in self.cache:
            try:
                self.cache[file_path] = Path(file_path).read_text(
                    encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                self.cache[file_path] = ""
        return self.cache[file_path]

    def get_text(self, source: MinimalSource) -> str:
        """Return the text a source location points to.

        Args:
            source: The file and character range to read.

        Returns:
            The text of that range, or "" if the file is unreadable.
        """
        text = self.read_file(source.file_path)
        return text[source.first_character_index:
                    source.last_character_index]