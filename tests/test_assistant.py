import httpx
import pytest
from fastapi.testclient import TestClient

from api import app
from rag.assistant import DATA, Assistant
from rag.documents import WORDS_PER_CHUNK, load_folder, load_pdf
from rag.generator import NOT_FOUND, ask_llm, check_citations


@pytest.fixture(scope="module")
def assistant():
    return Assistant()


@pytest.fixture(autouse=True)
def quote_mode(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)


def test_every_rule_has_text_and_a_source():
    chunks = load_folder(DATA)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text and c.source.startswith("http") for c in chunks if "#p" not in c.id)


def test_answer_quotes_the_rule_and_names_its_source(assistant):
    reply = assistant.ask("What is the family income limit for Pragati?")
    assert "8 lakh" in reply["answer"]
    assert reply["sources"][0]["scheme"].startswith("AICTE Pragati")


def test_naming_a_scheme_limits_the_search_to_it(assistant):
    found = assistant.retriever.search("What is the income limit for Reliance?", 5)
    assert {c.scheme for c, _ in found} == {"Reliance Foundation Undergraduate Scholarship"}


@pytest.mark.parametrize("question", ["What is the capital of France?", "???", "the"])
def test_refuses_questions_it_cannot_answer(assistant, question):
    reply = assistant.ask(question)
    assert reply["answer"] == NOT_FOUND and reply["sources"] == []


@pytest.mark.parametrize("answer, ok", [
    ("The limit is Rs 8 lakh [1].", True), ("The limit is Rs 8 lakh.", False),
    ("The limit is Rs 8 lakh [7].", False)])
def test_llm_answers_need_a_real_citation(answer, ok):
    assert (check_citations(answer, sources=3) != NOT_FOUND) is ok


def test_llm_receives_the_sources(assistant, monkeypatch):
    sent = {}

    def fake_model(request: httpx.Request) -> httpx.Response:
        sent["body"], sent["url"] = request.content.decode(), str(request.url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "8 lakh [1]"}}]})

    monkeypatch.setenv("LLM_BASE_URL", "http://model.test/v1/")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    chunks = [c for c, _ in assistant.retriever.search("Pragati income limit", 3)]
    client = httpx.Client(transport=httpx.MockTransport(fake_model))
    assert ask_llm("Pragati income limit", chunks, client) == "8 lakh [1]"
    assert sent["url"] == "http://model.test/v1/chat/completions" and "8 lakh" in sent["body"]


def test_long_pdf_pages_are_split_with_overlap(monkeypatch, tmp_path):
    class Page:
        def extract_text(self):
            return " ".join(f"w{i}" for i in range(200))

    monkeypatch.setattr("rag.documents.PdfReader", lambda path: type("R", (), {"pages": [Page()]})())
    first, second = load_pdf(tmp_path / "rules.pdf")
    assert first.section == "Page 1" and len(first.text.split()) == WORDS_PER_CHUNK
    assert second.text.split()[0] == "w90" and second.text.split()[-1] == "w199"


def test_api():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert len(client.get("/schemes").json()) >= 4
        reply = client.post("/ask", json={"question": "How much does Pragati pay a year?"})
        assert reply.status_code == 200 and "50,000" in reply.json()["answer"]
        assert client.post("/ask", json={"question": ""}).status_code == 422
