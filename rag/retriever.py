"""Hybrid search: BM25 keywords + word-vector similarity, merged by reciprocal rank fusion."""
import math
import re
from collections import Counter
from functools import lru_cache

import faiss
import numpy as np
import spacy
from nltk.stem import PorterStemmer

from .documents import Chunk

K1, B = 1.5, 0.75       # standard BM25 settings
RRF_K = 60              # standard reciprocal rank fusion setting
KEYWORD_WEIGHT = 4.0    # exact words are more reliable than word vectors in short rules
SOFT_MATCH = 0.6        # word pairs less similar than this do not count as related
SOFT_WEIGHT = 0.5       # a related word counts at most half as much as the exact word
# Words that appear in most questions and say nothing about which rule is needed.
GENERIC = {"scholarship", "scheme", "student", "get", "need", "apply", "give", "tell", "know",
           "want", "foundation", "undergraduate", "able", "possible", "happen", "allow", "take"}
KEEP = {"other"}        # a stop word in general English, but a real topic in these rules
# How students phrase things -> the words the rules use.
STUDENT_WORDS = {
    r"how many": "number", r"how much|money|stipend": "amount pay",
    r"how long|how many years": "duration last", r"last date|by when": "deadline last date",
    r"who can|eligible|eligibility|qualify": "eligible apply who",
    r"backlog|kt|reappear|flunk\w*": "fail subject", r"drop year|year gap|took a drop|a drop": "gap",
    r"brothers?|sisters?|siblings?": "sibling children family girls",
    r"another|other|second|two scholarships": "other", r"job|part[- ]time|intern\w*": "work",
    r"boys?|sons?|male": "boy son girls only", r"girls?|daughters?|female": "girl daughter",
    r"phone|call|contact|whatsapp": "helpline contact",
    r"error|wrong|typo|fix|mistake": "mistake correction", r"buy|spend|use the money": "money covers",
    r"seats?|places": "number", r"kept|quota": "reserved reservation", r"forgot|missed": "missing",
    r"masters?|m\.?tech|postgraduate|pg": "master's degree postgraduate",
    r"papers|certificates?|paperwork": "documents certificate", r"exam pattern": "test questions",
}


@lru_cache(maxsize=1)
def language_model():
    return spacy.load("en_core_web_md", exclude=["parser", "ner"])


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """'renew' and 'renewal' become the same token for keyword matching."""
    return PorterStemmer().stem(word)


def add_rule_words(question: str) -> str:
    extra = [words for pattern, words in STUDENT_WORDS.items()
             if re.search(rf"\b(?:{pattern})\b", question)]
    return " ".join([question, *extra])


def terms(text: str) -> list[str]:
    """Lower-case lemmas without stop words or punctuation."""
    return [t.lemma_.lower() for t in language_model()(text)
            if t.lower_ in KEEP or not (t.is_stop or t.is_punct or t.is_space)]


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokens = [terms(f"{c.section} {c.section} {c.text}") for c in chunks]
        self.counts = [Counter(map(stem, t)) for t in self.tokens]
        self.average_length = sum(map(len, self.tokens)) / len(chunks)
        seen = Counter(t for counts in self.counts for t in counts)
        self.idf = {t: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for t, n in seen.items()}
        self.unseen_idf = math.log(1 + (len(chunks) + 0.5) / 0.5)
        vectors = np.stack([self._embed(t) for t in self.tokens])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _embed(self, tokens: list[str]) -> np.ndarray:
        """Average word vector, giving rare words more weight."""
        vocab = language_model().vocab
        total = np.zeros(vocab.vectors_length, dtype="float32")
        for t in tokens:
            total += vocab[t].vector * self.idf.get(stem(t), self.unseen_idf)
        return total / (np.linalg.norm(total) or 1.0)

    def schemes_in(self, question: str) -> set[str]:
        q = question.lower()
        return {c.scheme for c in self.chunks
                if any(re.search(rf"\b{re.escape(a)}\b", q) for a in c.aliases)}

    def _query_terms(self, question: str, expand: bool = True) -> list[str]:
        """Drop scheme names: they choose the document, not the rule inside it."""
        q = question.lower()
        for alias in sorted({a for c in self.chunks for a in c.aliases}, key=len, reverse=True):
            q = re.sub(rf"\b{re.escape(alias)}('s)?\b", " ", q)
        return [t for t in terms(add_rule_words(q) if expand else q) if t not in GENERIC]

    def _bm25(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for i, counts in enumerate(self.counts):
            norm = K1 * (1 - B + B * len(self.tokens[i]) / self.average_length)
            scores[i] = sum(self.idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm)
                            for t in map(stem, query) if t in counts)
        return scores

    def _vector(self, query: list[str]) -> np.ndarray:
        found, ids = self.index.search(self._embed(query)[None, :], len(self.chunks))
        scores = np.zeros(len(self.chunks))
        scores[ids[0]] = found[0]
        return scores

    def coverage(self, question: str, text: str) -> float:
        """Share of the question's meaning found in the text, from 0 to 1.

        Exact words count fully and related words count by similarity. Rare words weigh more,
        so one unknown topic in a question pulls the score down.
        """
        query = self._query_terms(question, expand=False) or self._query_terms(question)
        target = set(terms(text))
        if not query or not target:
            return 0.0
        stems = set(map(stem, target))
        vocab, total, matched = language_model().vocab, 0.0, 0.0
        for t in query:
            weight = self.idf.get(stem(t), self.unseen_idf)
            total += weight
            if stem(t) in stems:
                matched += weight
            elif any(stem(w) in stems for w in terms(add_rule_words(t)) if w != t):
                matched += weight
            elif vocab[t].has_vector:
                best = max((vocab[t].similarity(vocab[w]) for w in target if vocab[w].has_vector),
                           default=0.0)
                matched += weight * SOFT_WEIGHT if best >= SOFT_MATCH else 0.0
        return matched / total

    def search(self, question: str, k: int = 3, mode: str = "hybrid",
               use_scheme: bool = True, expand: bool = True) -> list[tuple[Chunk, float]]:
        """Best k chunks with their scores. mode is 'bm25', 'vector' or 'hybrid'."""
        query = self._query_terms(question, expand)
        if not query:
            return []
        named = self.schemes_in(question) if use_scheme else set()
        allowed = [i for i, c in enumerate(self.chunks) if not named or c.scheme in named]
        rankings = {"bm25": [self._bm25], "vector": [self._vector],
                    "hybrid": [self._bm25, self._vector]}[mode]
        weights = [KEYWORD_WEIGHT, 1.0] if mode == "hybrid" else [1.0]
        fused = Counter()
        for weight, score in zip(weights, rankings):
            values = score(query)
            for rank, i in enumerate(sorted(allowed, key=lambda i: -values[i]), start=1):
                fused[i] += weight / (RRF_K + rank)
        return [(self.chunks[i], s) for i, s in fused.most_common(k)]
