import re
import textwrap
import time
import ollama
from functools import cache
from rag.data_loader import embed_hybrid
from rag.vector_db import QdrantStorage
from dataclasses import asdict, dataclass
from rag.vehicle import RerankWeights, parse_vehicle, rerank, year_notice

PROMPT_VERSION = "v3"

@dataclass(frozen=True)
class PipelineConfig:
    llm_model: str = "qwen3:8b"
    top_k: int = 10
    temperature: float = 0.2
    num_ctx: int = 8192
    num_predict: int = 1024
    prompt_version: str = PROMPT_VERSION
    rerank: bool = True          # prefer manuals matching the vehicle named in the question
    pool_k: int = 20             # candidates per search before reranking
    sparse_weight: float = 0.0   # keyword (BGE-M3 sparse) blend; 0 = dense only (0.1-0.3 did not beat it)
    same_model_only: bool = True # drop other models' chunks when the asked model has any hit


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


def retrieve(question: str, top_k: int = 10, vehicle: dict | None = None,
             rerank_on: bool = True, pool_k: int = 20,
             same_model_only: bool = True, sparse_weight: float = 0.0) -> list[dict]:
    """Dense search; if the vehicle is known, also search that vehicle's manuals
    and rerank so the closest make/model/year wins."""
    dense, sparse = embed_hybrid([question])
    query_vec, sq = dense[0], sparse[0]
    store = get_store()
    kw = {"sparse_query": sq, "sparse_weight": sparse_weight}
    vehicle = vehicle if vehicle is not None else parse_vehicle(question)
    if not (rerank_on and (vehicle.get("make") or vehicle.get("model"))):
        return store.search(query_vec, top_k, **kw)

    pool = store.search(query_vec, pool_k, **kw)
    if vehicle.get("model"):
        pool += store.search(query_vec, pool_k, make=vehicle["make"], model=vehicle["model"], **kw)
    unique = list({h["chunk_id"]: h for h in pool}.values())
    ranked = rerank(unique, vehicle, RerankWeights(pool_k=pool_k))
    if same_model_only and vehicle.get("model"):
        # Other models' chunks only confuse the LLM (e.g. Black Series speed given for a plain GT).
        # Any year of the right model is kept, so nearby years still answer with a notice.
        same = [h for h in ranked
                if h.get("make") == vehicle["make"] and h.get("model") == vehicle["model"]]
        if same:
            ranked = same
    return ranked[:top_k]


def _label(hit: dict) -> str:
    vehicle = " ".join(str(hit[k]) for k in ("year", "make", "model") if hit.get(k))
    return f"{hit['chunk_id']} | {vehicle} | p.{hit['page']}"


def build_prompt(hits: list[dict], question: str, notice: dict | None = None) -> tuple[str, str]:
    context = "\n\n".join(f"[{_label(h)}]\n{h['text']}" for h in hits)
    extra = ""
    if notice:
        extra = ("\n\nNote: the user's exact vehicle year is not covered by the context above. "
                 "Answer from the context but do not claim it is specific to the user's year.")
    user = f"Context:\n\n{context}\n\nQuestion:\n\n{question}{extra}\n\nAnswer using only the context above."
    return SYSTEM_PROMPT, user


def generate(system_prompt: str, user_content: str, cfg: PipelineConfig) -> dict:
    response = ollama.chat(
        model=cfg.llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        think=False,   # qwen3 otherwise can spend the whole token budget "thinking" and return nothing
        options={
            "temperature": cfg.temperature,
            "num_ctx": cfg.num_ctx,
            "num_predict": cfg.num_predict,
        },
    )
    text = response["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()   # unterminated block (cut off)
    return {
        "text": text,
        "truncated": response.get("done_reason") == "length",
        "prompt_tokens": response.get("prompt_eval_count"),
        "completion_tokens": response.get("eval_count"),
    }


_CITE = re.compile(r"[a-z0-9][a-z0-9-]*:\d{5}")


def answer_question(question: str, cfg: PipelineConfig = PipelineConfig(),
                    vehicle: dict | None = None) -> dict:
    """`vehicle` ({make, model, year}) overrides what is parsed from the question;
    the chat will pass the selected car's profile here."""
    t0 = time.perf_counter()
    vehicle = vehicle if vehicle is not None else parse_vehicle(question)
    hits = retrieve(question, cfg.top_k, vehicle, cfg.rerank, cfg.pool_k, cfg.same_model_only,
                    cfg.sparse_weight)
    notice = year_notice(vehicle, hits)
    t1 = time.perf_counter()

    system_prompt, user_content = build_prompt(hits, question, notice)
    gen = generate(system_prompt, user_content, cfg)
    t2 = time.perf_counter()

    retrieved_ids = {h["chunk_id"] for h in hits}
    cited = list(dict.fromkeys(_CITE.findall(gen["text"])))
    return {
        "question": question,
        "vehicle": vehicle,
        "notice": notice,
        "answer": gen["text"],
        "hits": hits,
        "cited_chunk_ids": cited,
        "invalid_citations": [c for c in cited if c not in retrieved_ids],
        "latency_ms": {"retrieve": round((t1 - t0) * 1000), "generate": round((t2 - t1) * 1000)},
        "tokens": {"prompt": gen["prompt_tokens"], "completion": gen["completion_tokens"]},
        "truncated": gen["truncated"],
        "config": asdict(cfg),
    }
