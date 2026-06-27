"""Offline evaluation harness for DocuMind.

Measures the two things that matter for a RAG system:
  1. Retrieval accuracy — did the correct page rank in the top-k chunks?
  2. Answer faithfulness (lightweight) — does the generated answer contain the
     expected ground-truth fact(s)?

It also reports latency and token usage per question so you can reason about
speed and cost. Run:  python -m eval.eval   (from the project root)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import rag, vectorstore  # noqa: E402
from app.ingest import chunk_pdf  # noqa: E402


def consume(stream) -> str:
    return "".join(stream)


def main() -> int:
    spec = json.loads((ROOT / "eval" / "qa.json").read_text())
    pdf = ROOT / spec["document"]

    print(f"Indexing {pdf.name} …")
    vectorstore.clear()
    vectorstore.add_document("eval", pdf.name, chunk_pdf(str(pdf)))

    cases = spec["cases"]
    retrieval_hits = answer_hits = 0
    total_ms = total_tokens = 0

    print(f"\nRunning {len(cases)} eval cases\n" + "=" * 72)
    for c in cases:
        token_stream, sources, meta = rag.answer(c["question"])
        t0 = time.perf_counter()
        ans = consume(token_stream)
        gen_ms = int((time.perf_counter() - t0) * 1000)

        pages = {s["page"] for s in sources}
        r_hit = c["expected_page"] in pages
        a_hit = all(kw.lower() in ans.lower() for kw in c["must_include"])
        retrieval_hits += r_hit
        answer_hits += a_hit

        stats = meta.get("stats", {})
        toks = (stats.get("prompt_tokens") or 0) + (stats.get("completion_tokens") or 0)
        total_ms += meta.get("retrieval_ms", 0) + gen_ms
        total_tokens += toks

        print(f"Q: {c['question']}")
        print(f"   retrieval {'✓' if r_hit else '✗'} (want p.{c['expected_page']}, got {sorted(pages)})"
              f"   answer {'✓' if a_hit else '✗'} (need {c['must_include']})")
        print(f"   {meta.get('retrieval_ms',0)+gen_ms} ms · {toks} tokens · {ans[:80].strip()}…\n")

    n = len(cases)
    print("=" * 72)
    print(f"Retrieval accuracy : {retrieval_hits}/{n}  ({100*retrieval_hits//n}%)")
    print(f"Answer faithfulness: {answer_hits}/{n}  ({100*answer_hits//n}%)")
    print(f"Avg latency        : {total_ms//n} ms/question")
    print(f"Avg tokens         : {total_tokens//n} tokens/question")
    return 0 if retrieval_hits == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
