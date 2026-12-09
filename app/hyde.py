"""HyDE pipeline: hypothesise -> retrieve -> score -> rank -> grounded answer."""
import numpy as np

from . import llm
from .store import Store

TOP_K = 3  # evidence chunks per hypothesis
N_HYP = 5  # hypotheses generated

HYDE_SYSTEM = (
    "You are a HyDE generator. Given a question, write distinct hypothetical answer passages "
    "(2-4 sentences each, in the style of a document that would contain the answer). Each should "
    "take a different plausible stance. Return ONLY a JSON array of objects: "
    '{"hypothesis": str, "confidence": float 0-1 (your honest belief it is correct)}.'
)


def generate_hypotheses(question: str) -> list[dict]:
    raw = llm.chat(HYDE_SYSTEM, f"Question: {question}\nGenerate {N_HYP} hypotheses.")
    return llm.extract_json(raw)[:N_HYP]


def run(store: Store, question: str) -> dict:
    if not store.ready:
        raise ValueError("Upload documents first.")
    hyps = generate_hypotheses(question)
    texts = [str(h["hypothesis"]) for h in hyps]
    sims = store.similarities(texts)  # (hypotheses, chunks)
    scale = max(float(sims.max()), 1e-9)

    scored = []
    for h, text, row in zip(hyps, texts, sims):
        idx = np.argsort(row)[::-1][:TOP_K]
        support = float(np.mean(row[idx])) / scale
        llm_conf = min(max(float(h.get("confidence", 0.5)), 0.0), 1.0)
        scored.append(
            {
                "hypothesis": text,
                "confidence": round(0.5 * support + 0.5 * llm_conf, 3),
                "retrieval_support": round(support, 3),
                "llm_confidence": round(llm_conf, 3),
                "evidence": [
                    {
                        "source": store.chunks[i]["source"],
                        "text": store.chunks[i]["text"],
                        "similarity": round(float(row[i]), 3),
                    }
                    for i in idx
                ],
            }
        )
    scored.sort(key=lambda x: x["confidence"], reverse=True)
    top = scored[:3]
    for rank, h in enumerate(top, 1):
        h["rank"] = rank

    ctx = "\n\n".join(f"[{e['source']}] {e['text']}" for e in top[0]["evidence"])
    answer = llm.chat(
        "Answer the question using only the provided context. If insufficient, say so.",
        f"Context:\n{ctx}\n\nLikely hypothesis: {top[0]['hypothesis']}\n\nQuestion: {question}",
        800,
    )
    return {"question": question, "hypotheses": top, "answer": answer, "model": llm.model_name()}
