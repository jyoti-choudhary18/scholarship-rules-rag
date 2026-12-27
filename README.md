# Scholarship Rules Assistant (RAG)

Ask a question about a scholarship in plain English and get the rule, with its source. If the rule is not in the documents, the assistant says so.

```text
$ python ask.py "What happens to my Pragati scholarship if I fail a year?"

AICTE Pragati Scholarship (Degree): A student who is not promoted to the next class
loses the scholarship. A student who fails or drops out cannot get it again in later years. [1]

[1] AICTE Pragati Scholarship (Degree) - Failing a year
    https://www.aicte.gov.in/...
```

It covers four Indian scholarships: AICTE Pragati (Degree), Prime Minister's Scholarship Scheme (KSB), Reliance Foundation Undergraduate, and PM-USP Central Sector.

**Tools:** Python, FAISS, spaCy, BM25, FastAPI, Docker, Pytest, GitHub Actions

## How it works

```text
question -> find scheme name -> keyword search (BM25)  \
                                                        > merge -> confident? -> answer + source
                             -> word vectors (FAISS)   /              |
                                                                      no -> "I could not find this"
```

1. **Chunking:** each rule is one chunk, so a citation points to one rule. PDFs are split into overlapping windows by page.
2. **Search:** keyword and vector results are merged with weighted reciprocal rank fusion. A scheme named in the question limits the search to that scheme.
3. **Student wording:** phrases such as "backlog" or "last date" are linked to the words the rules use.
4. **Refusal:** if too little of the question's meaning appears in the rules, the assistant does not answer.
5. **Answer:** by default it quotes the rule word for word. With a language model connected, the model writes the answer from the top three rules, and any answer without a valid citation is rejected.

## Results

Settings were chosen on 64 tuning questions. The scores below come from 46 separate test questions: 34 with an answer and 12 without.

| Search method | Right rule first | Right rule in top 3 |
|---|---|---|
| Word vectors | 29% | 53% |
| Keywords (BM25) | 53% | 76% |
| Hybrid | 62% | 71% |
| Hybrid + scheme filter | 65% | 85% |
| **Hybrid + filter + student words** | **74%** | **91%** |

| Full system, quoting mode | Score |
|---|---|
| Answer contains the right fact | 20 of 34 |
| Refuses a question it cannot answer | 11 of 12 |

## What it gets wrong

- **It refuses some questions it could answer.** "Can I switch my branch and still keep PMSS?" is refused because the rules say "stream".
- **The right rule is often second or third.** Quoting mode shows only the top rule for each scheme, which is why 91% in the top three becomes 20 of 34 answers.
- **A familiar word can mislead it.** "Can I use PMSS for a home loan?" should be refused but gets a rule about courses.
- **Language model mode has not been scored yet**, so the results above do not apply to it.

Every mistake on the test set is listed in `eval/results.json`.

## Next steps

- Replace averaged word vectors with a sentence-transformer model and compare the scores.
- Score language model mode on the same test questions.
- Collect real questions from students for a larger test set.

## Run it

Needs Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python ask.py "What is the income limit for Pragati?"
uvicorn api:app --reload           # then open http://127.0.0.1:8000/docs
pytest                             # tests
python -m eval.run_eval            # evaluation
```

With Docker: `docker build -t scholarship-rag . && docker run -p 8000:8000 scholarship-rag`

### Optional: connect a language model

Any OpenAI-compatible API works. For a free local model with [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.2
python ask.py "Can I take another scholarship along with Pragati?"
```

For a hosted model, also set `LLM_API_KEY`. Never commit the key.

### Add your own documents

Put PDFs with selectable text in `data/pdfs/`, or add a Markdown file like those in `data/`. Then run it again.

## Data

The files in `data/` are short plain-language summaries of the scheme documents linked at the top of each file, checked on 27 December 2026. Rules change, and some links are for an earlier year, so confirm with the official portal before applying. This project is not connected to any scholarship provider.
