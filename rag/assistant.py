"""Question in, sourced answer out."""
import os
from pathlib import Path

from .documents import load_folder
from .generator import NOT_FOUND, ask_llm, quote
from .retriever import Retriever

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_COVERAGE = 0.5  # chosen on the tuning questions only, see eval/run_eval.py


class Assistant:
    def __init__(self, folder: Path = DATA, min_coverage: float = MIN_COVERAGE):
        self.retriever = Retriever(load_folder(folder))
        self.min_coverage = min_coverage

    def confidence(self, question: str, chunks) -> float:
        return max((self.retriever.coverage(question, f"{c.section}. {c.text}") for c in chunks),
                   default=0.0)

    def ask(self, question: str, k: int = 3) -> dict:
        chunks = [c for c, _ in self.retriever.search(question, k)]
        confidence = self.confidence(question, chunks)
        answer = NOT_FOUND
        if confidence >= self.min_coverage:
            if os.getenv("LLM_BASE_URL"):
                answer = ask_llm(question, chunks)
            else:
                chunks = [c for c in chunks if self.confidence(question, [c]) >= self.min_coverage]
                answer = quote(question, chunks, self.retriever.coverage)
        cited = [(i, c) for i, c in enumerate(chunks, start=1) if f"[{i}]" in answer]
        return {"question": question, "answer": answer, "found": answer != NOT_FOUND,
                "confidence": round(confidence, 2),
                "sources": [{"number": i, "scheme": c.scheme, "section": c.section,
                             "link": c.source} for i, c in cited]}
