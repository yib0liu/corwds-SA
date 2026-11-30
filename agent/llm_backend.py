"""Model-agnostic, batched local LLM inference backends (default: llm/Qwen3-4B).

Supports:
- QwenTransformersBackend: local text-only AutoModelForCausalLM with left-padded cross-group
  batching, bfloat16, and explicit Qwen3 `enable_thinking` control (default False).
- VLLMBackend: optional vLLM backend with guided JSON decoding and automatic prefix caching.
- MockLLMBackend: deterministic programmable backend for Stage 0 contract tests (no GPU).
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .schemas import AgentSystemConfig


@dataclass
class BatchGenerationStats:
    batch_size: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0
    model_path: str = ""
    backend: str = ""


class LLMBackend(ABC):
    """Abstract interface for batched independent per-agent generation."""

    def __init__(self, config: AgentSystemConfig) -> None:
        self.config = config
        self.total_calls: int = 0
        self.total_batches: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_wall_s: float = 0.0

    @abstractmethod
    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[list[str], BatchGenerationStats]:
        """Generate one independent completion per message list in `batch_messages`."""


class MockLLMBackend(LLMBackend):
    """Deterministic programmable backend for Stage 0 contract and replay tests."""

    def __init__(
        self,
        config: AgentSystemConfig,
        handler: Callable[[list[dict[str, str]], int], str | dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(config)
        self._handler = handler

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[list[str], BatchGenerationStats]:
        t0 = time.perf_counter()
        outputs: list[str] = []
        p_toks = 0
        c_toks = 0
        for idx, msgs in enumerate(batch_messages):
            p_toks += sum(len(m["content"]) // 4 for m in msgs)
            if self._handler is not None:
                res = self._handler(msgs, idx)
                text = json.dumps(res) if isinstance(res, dict) else str(res)
            else:
                text = json.dumps(
                    {
                        "agent_id": idx,
                        "base_version": 0,
                        "decision_type": "review",
                        "state_patch": {},
                        "belief_updates": [],
                        "actions": [{"type": "CONTINUE"}],
                        "protocol_ops": [],
                        "messages": [],
                        "next_review_after_seconds": 25,
                        "decision_summary": "Mock continue.",
                    }
                )
            c_toks += len(text) // 4
            outputs.append(text)
        dt = time.perf_counter() - t0
        self.total_calls += len(outputs)
        self.total_batches += 1
        self.total_prompt_tokens += p_toks
        self.total_completion_tokens += c_toks
        self.total_wall_s += dt
        return outputs, BatchGenerationStats(
            batch_size=len(outputs),
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            wall_s=dt,
            model_path="mock",
            backend="mock",
        )


class QwenTransformersBackend(LLMBackend):
    """Batched local Qwen3 (or any CausalLM) backend using HuggingFace transformers."""

    def __init__(self, config: AgentSystemConfig, repo_root: Path | None = None) -> None:
        super().__init__(config)
        model_p = Path(config.model_path)
        if not model_p.is_absolute() and repo_root is not None:
            model_p = (repo_root / model_p).resolve()
        self.model_path = str(model_p)
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device_map = "cuda" if torch.cuda.is_available() else None
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=dtype,
            device_map=device_map,
            local_files_only=True,
        )
        model.eval()
        self._tokenizer = tok
        self._model = model

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        assert self._tokenizer is not None
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.config.enable_thinking,
            )
        except TypeError:
            # Non-Qwen3 tokenizers may not accept enable_thinking
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[list[str], BatchGenerationStats]:
        if not batch_messages:
            return [], BatchGenerationStats(model_path=self.model_path, backend="transformers")

        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        t0 = time.perf_counter()

        prompts = [self._format_prompt(msgs) for msgs in batch_messages]
        enc = self._tokenizer(prompts, return_tensors="pt", padding=True)
        device = next(self._model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}

        input_len = int(enc["input_ids"].shape[1])
        p_toks = int(enc["attention_mask"].sum().item())

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(self.config.max_new_tokens),
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if self.config.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(self.config.temperature)
            gen_kwargs["top_p"] = float(self.config.top_p)
        else:
            gen_kwargs["do_sample"] = False
        if self.config.repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = float(self.config.repetition_penalty)

        with torch.no_grad():
            out_ids = self._model.generate(**enc, **gen_kwargs)

        texts: list[str] = []
        c_toks = 0
        for row in out_ids:
            gen = row[input_len:]
            c_toks += int((gen != self._tokenizer.pad_token_id).sum().item())
            txt = self._tokenizer.decode(gen, skip_special_tokens=True).strip()
            texts.append(txt)

        dt = time.perf_counter() - t0
        self.total_calls += len(texts)
        self.total_batches += 1
        self.total_prompt_tokens += p_toks
        self.total_completion_tokens += c_toks
        self.total_wall_s += dt
        return texts, BatchGenerationStats(
            batch_size=len(texts),
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            wall_s=dt,
            model_path=self.model_path,
            backend="transformers",
        )


class VLLMBackend(LLMBackend):
    """Optional vLLM backend with automatic prefix caching and guided JSON decoding."""

    def __init__(self, config: AgentSystemConfig, repo_root: Path | None = None) -> None:
        super().__init__(config)
        model_p = Path(config.model_path)
        if not model_p.is_absolute() and repo_root is not None:
            model_p = (repo_root / model_p).resolve()
        self.model_path = str(model_p)
        self._llm = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM  # type: ignore

        self._llm = LLM(
            model=self.model_path,
            dtype="bfloat16",
            enable_prefix_caching=True,
            seed=self.config.seed,
        )
        self._tokenizer = self._llm.get_tokenizer()

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[list[str], BatchGenerationStats]:
        if not batch_messages:
            return [], BatchGenerationStats(model_path=self.model_path, backend="vllm")
        from vllm import SamplingParams  # type: ignore

        self._ensure_loaded()
        assert self._llm is not None and self._tokenizer is not None
        t0 = time.perf_counter()

        prompts = []
        for msgs in batch_messages:
            try:
                prompts.append(
                    self._tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.config.enable_thinking,
                    )
                )
            except TypeError:
                prompts.append(
                    self._tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

        sp_kwargs: dict[str, Any] = {
            "max_tokens": int(self.config.max_new_tokens),
            "temperature": float(self.config.temperature),
            "top_p": float(self.config.top_p),
            "seed": int(self.config.seed),
        }
        if self.config.repetition_penalty > 1.0:
            sp_kwargs["repetition_penalty"] = float(self.config.repetition_penalty)
        if json_schema is not None:
            try:
                from vllm.sampling_params import GuidedDecodingParams  # type: ignore

                sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=json_schema)
            except Exception:
                pass

        outputs = self._llm.generate(prompts, SamplingParams(**sp_kwargs))
        texts = [o.outputs[0].text.strip() for o in outputs]
        p_toks = sum(len(o.prompt_token_ids) for o in outputs)
        c_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
        dt = time.perf_counter() - t0
        self.total_calls += len(texts)
        self.total_batches += 1
        self.total_prompt_tokens += p_toks
        self.total_completion_tokens += c_toks
        self.total_wall_s += dt
        return texts, BatchGenerationStats(
            batch_size=len(texts),
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            wall_s=dt,
            model_path=self.model_path,
            backend="vllm",
        )


def build_backend(
    config: AgentSystemConfig,
    *,
    repo_root: Path | None = None,
    mock_handler: Callable[[list[dict[str, str]], int], str | dict[str, Any]] | None = None,
) -> LLMBackend:
    if config.backend == "mock":
        return MockLLMBackend(config, handler=mock_handler)
    if config.backend == "vllm":
        return VLLMBackend(config, repo_root=repo_root)
    return QwenTransformersBackend(config, repo_root=repo_root)
