"""
Thin wrapper around a local Hugging Face causal LM used for:
  1. Triage classification (structured, short output)
  2. Answer generation (grounded in retrieved passages)

Model: Qwen/Qwen2.5-0.5B-Instruct
  - 0.5B params -> runs on CPU in a few seconds per call, ~1GB download.
  - Instruction-tuned, follows a system/user chat template reliably enough
    for short structured tasks like this.
  - Swap-friendly: anything loadable via AutoModelForCausalLM works, so a
    machine with a GPU can drop in a larger instruct model (e.g. a 3B/7B
    model) by changing MODEL_NAME below -- no other code changes needed.

Kept deliberately simple (no batching, no streaming) since correctness of
integration matters more than throughput for this assignment.
"""
from __future__ import annotations
import time
from typing import Optional

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "main"  # pin a commit hash here for full reproducibility


class LocalLLM:
    def __init__(self, model_name: str = MODEL_NAME, revision: str = MODEL_REVISION, max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=torch.float32,  # CPU-safe; use bfloat16/float16 on GPU
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.load_time_seconds = round(time.time() - t0, 2)

    def chat(self, system_prompt: str, user_prompt: str, max_new_tokens: Optional[int] = None) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        t0 = time.time()
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,          # deterministic: important for a support agent
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency = round(time.time() - t0, 2)

        generated = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self.last_latency_seconds = latency
        return text.strip()
