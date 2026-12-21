import re
import textwrap
import time
from dataclasses import asdict, dataclass
from functools import cache

import ollama

from data_loader import embed_texts
from vector_db import QdrantStorage

PROMPT_VERSION = "v2"

@dataclass(frozen=True)
class PipelineConfig:
    llm_model: str = "qwen3:8b"
    top_k: int = 5
    temperature: float = 0.2
    num_ctx: int = 8192
    num_predict: int = 1024
    prompt_version: str = PROMPT_VERSION


SYSTEM_PROMPT = textwrap.dedent("""\
    You are a vehicle owner's-manual question-answering assistant.

    Answer using ONLY the provided context.

    Rules:
    - Do not invent or assume information. Do not use outside knowledge.
    - If the answer is not in the context, say you don't have enough information.
    - Each context block starts with a label in square brackets: chunk id, vehicle, page.
    - The context may cover different models or years. Only use a chunk if it matches
      the vehicle the question asks about; if the question names no vehicle and the
      chunks disagree, say which vehicle each answer applies to.
    - After each claim, cite the chunk id it came from, e.g. [mb-amg-gt-2020-om:00012].
    - Keep answers clear and concise.
""")

@cache
def get_store() -> QdrantStorage:
    return QdrantStorage()


def retrieve(question: str, top_k: int = 5, make: str | None = None,
             model: str | None = None) -> list[dict]:
    query_vec = embed_texts([question])[0]
    return get_store().search(query_vec, top_k, make=make, model=model)


def _label(hit: dict) -> str:
    vehicle = " ".join(str(hit[k]) for k in ("year", "make", "model") if hit.get(k))
    return f"{hit['chunk_id']} | {vehicle} | p.{hit['page']}"


def build_prompt(hits: list[dict], question: str) -> tuple[str, str]:
    context = "\n\n".join(f"[{_label(h)}]\n{h['text']}" for h in hits)
    user = f"Context:\n\n{context}\n\nQuestion:\n\n{question}\n\nAnswer using only the context above."
    return SYSTEM_PROMPT, user


def generate(system_prompt: str, user_content: str, cfg: PipelineConfig) -> dict:
    response = ollama.chat(
        model=cfg.llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content + "\n/no_think"},
        ],
        options={
            "temperature": cfg.temperature,
            "num_ctx": cfg.num_ctx,
            "num_predict": cfg.num_predict,
        },
    )
    text = response["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return {
        "text": text,
        "prompt_tokens": response.get("prompt_eval_count"),
        "completion_tokens": response.get("eval_count"),
    }


_CITE = re.compile(r"[a-z0-9][a-z0-9-]*:\d{5}")


def answer_question(question: str, cfg: PipelineConfig = PipelineConfig(),
                    make: str | None = None, model: str | None = None) -> dict:
    t0 = time.perf_counter()
    hits = retrieve(question, cfg.top_k, make=make, model=model)
    t1 = time.perf_counter()

    system_prompt, user_content = build_prompt(hits, question)
    gen = generate(system_prompt, user_content, cfg)
    t2 = time.perf_counter()

    retrieved_ids = {h["chunk_id"] for h in hits}
    cited = list(dict.fromkeys(_CITE.findall(gen["text"])))
    return {
        "question": question,
        "answer": gen["text"],
        "hits": hits,
        "cited_chunk_ids": cited,
        "invalid_citations": [c for c in cited if c not in retrieved_ids],
        "latency_ms": {"retrieve": round((t1 - t0) * 1000), "generate": round((t2 - t1) * 1000)},
        "tokens": {"prompt": gen["prompt_tokens"], "completion": gen["completion_tokens"]},
        "config": asdict(cfg),
    }
