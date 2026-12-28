"""Answer-generation utilities for retrieved RAG sources."""

from src.models import MinimalSource

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel

MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_MESSAGE = ("You are an assistant that answers questions about vLLM."
                  "The context consists of excerpts from the vLLM source "
                  "code and documentation."
                  "Answer the question using only these excerpts."
                  "Do not use knowledge from outside the excerpts. "
                  "When the excerpts show an exact name, "
                  "flag or value, quote it exactly. "
                  "Answer concisely but completely. "
                  "When the answer is a command, "
                  "a code snippet or a configuration, give it in full. "
                  "If none of the excerpts contain the answer, "
                  "say that you could not find it in the provided sources.")
NO_CONTEXT_ANSWER = ("I could not find relevant information in the "
                     "indexed sources to answer this question.")


class Generator:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
                                        MODEL_NAME,
                                        torch_dtype="auto",
                                        device_map="auto"
                                    )
        self.model.eval()
        self.max_context_tokens: int = 3000

    def generate(self, question: str, context: list[tuple[str, str]],
                 max_new_tokens: int = 256,) -> str:
        user_message = "Context: \n\n"
        parts: list[str] = []
        context_length: int = 0
        for number, (path, text) in enumerate(context, start=1):
            context_length += len(self.tokenizer.encode(text))
            if context_length > self.max_context_tokens:
                break
            if not text.strip():
                continue
            parts.append(f"[{number}] {path}\n{text}")
        if not parts:
            return NO_CONTEXT_ANSWER
        user_message += "\n\n".join(parts)
        user_message += f"\n\nQuestion:\n{question}"
        user_message += ("\n\nAnswer using only the excerpts above. "
                         "If they do not contain the answer, say so.")
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_message}
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer([prompt_text],
                                return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )  # type: ignore[operator]
        output_ids = generated_ids[0][len(inputs.input_ids[0]):].tolist() 
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return content


class SourceLoader:
    def __init__(self) -> None:
        self.cache: dict[str, str] = {}

    def read_file(self, file_path: str) -> str:
        if file_path not in self.cache:
            try:
                self.cache[file_path] = (Path(file_path).read_text
                                         (encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                self.cache[file_path] = ""
        return self.cache[file_path]

    def get_text(self, source: MinimalSource) -> str:
        text = self.read_file(source.file_path)
        return text[source.first_character_index:source.last_character_index]