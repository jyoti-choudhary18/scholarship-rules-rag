"""Measure search quality, answer quality and refusals.

Usage: python -m eval.run_eval
The refusal threshold is chosen on the 'tune' questions. Scores come from the 'test' questions.
"""
import json
from pathlib import Path

import numpy as np

from rag.assistant import MIN_COVERAGE, Assistant

HERE = Path(__file__).parent
# name: (search mode, filter by scheme name, add rule words for student phrases)
VERSIONS = {"Keywords (BM25)": ("bm25", False, False), "Word vectors": ("vector", False, False),
            "Hybrid": ("hybrid", False, False), "Hybrid + scheme filter": ("hybrid", True, False),
            "Hybrid + filter + student words": ("hybrid", True, True)}


def search_scores(assistant, questions, mode, use_scheme, expand):
    ranks = []
    for q in questions:
        found = [c.id for c, _ in assistant.retriever.search(q["question"], 10, mode, use_scheme,
                                                             expand)]
        ranks.append(found.index(q["section"]) + 1 if q["section"] in found else None)
    return {"hit@1": np.mean([r == 1 for r in ranks]),
            "hit@3": np.mean([r is not None and r <= 3 for r in ranks]),
            "mrr@10": np.mean([1 / r if r else 0 for r in ranks])}


def refusal_accuracy(assistant, questions, threshold):
    """Average of 'answers real questions' and 'refuses the rest'."""
    ok = {True: [], False: []}
    for q in questions:
        chunks = [c for c, _ in assistant.retriever.search(q["question"], 3)]
        answered = assistant.confidence(q["question"], chunks) >= threshold
        ok[q["section"] is not None].append(answered == (q["section"] is not None))
    return (np.mean(ok[True]) + np.mean(ok[False])) / 2


def main():
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    tune = [q for q in questions if q["split"] == "tune"]
    test = [q for q in questions if q["split"] == "test"]
    real = [q for q in test if q["section"]]
    other = [q for q in test if not q["section"]]
    assistant = Assistant()

    grid = np.round(np.arange(0.3, 0.95, 0.05), 2)
    scores = [refusal_accuracy(assistant, tune, t) for t in grid]
    best = [float(t) for t, s in zip(grid, scores) if s == max(scores)]
    print(f"Best thresholds on tuning questions: {best} | in use: {MIN_COVERAGE}")

    results = {"test_questions": {"answerable": len(real), "unanswerable": len(other)},
               "search": {}, "answers": {}, "mistakes": []}
    for name, version in VERSIONS.items():
        results["search"][name] = {k: round(float(v), 3) for k, v in
                                   search_scores(assistant, real, *version).items()}
        print(f"{name:32}", results["search"][name])

    correct = refused = 0
    for q in real:
        reply = assistant.ask(q["question"])
        if reply["found"] and q["fact"].lower() in reply["answer"].lower():
            correct += 1
        else:
            results["mistakes"].append({"question": q["question"], "expected": q["fact"],
                                        "answer": reply["answer"]})
    for q in other:
        reply = assistant.ask(q["question"])
        if reply["found"]:
            results["mistakes"].append({"question": q["question"], "expected": "refusal",
                                        "answer": reply["answer"]})
        else:
            refused += 1
    results["answers"] = {"correct": f"{correct}/{len(real)}", "refused": f"{refused}/{len(other)}"}
    print("Answers with the right fact:", results["answers"]["correct"])
    print("Unanswerable questions refused:", results["answers"]["refused"])
    for m in results["mistakes"]:
        print("  MISS:", m)
    (HERE / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
