# DocuMind AI — Tiny RAG Document Q&A

A small, beginner-friendly Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, and the OpenAI API. Upload documents, retrieve relevant passages with embeddings, and ask an LLM to answer using those passages as context.

## Features

- Upload PDF, TXT, and Markdown documents in the Streamlit UI.
- Split documents into overlapping text chunks.
- Create vector embeddings with `text-embedding-3-small`.
- Retrieve the top-k passages using cosine similarity.
- Generate grounded answers with `gpt-4o-mini`.
- Show the source passages used for each answer.
- Evaluate answers with token F1 and retrieval hit@k.
- Includes sample documents, an evaluation dataset, and unit tests.

## Architecture

```text
Documents (PDF / TXT / MD)
          |
          v
    Text extraction
          |
          v
   Chunking + overlap
          |
          v
 OpenAI embedding API -----> In-memory vector index
                                      |
Question ----------------------------+
   |
   v
Question embedding -> Top-k similarity search
                              |
                              v
                    Retrieved context
                              |
                              v
                       Chat LLM API
                              |
                              v
                   Answer + source passages
```

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/documind-ai.git
cd documind-ai
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Copy `.env.example` to `.env`, then add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Do not commit `.env` or share your API key. The app and evaluation script load `.env` automatically. Do not commit `.env` or share your API key.

### 5. Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, upload documents, click **Index documents**, and ask a question.

## Evaluation

The evaluation dataset is `data/eval_questions.jsonl`. Each line contains:

```json
{
  "question": "What does retrieval hit rate measure?",
  "reference_answer": "It checks whether an expected source appears in the top-k results.",
  "expected_sources": ["evaluation_notes.txt"]
}
```

Run:

```bash
python evaluate.py
```

Optional arguments:

```bash
python evaluate.py --dataset data/eval_questions.jsonl --top-k 4 --output evaluation_results.json
```

### Metrics

- **Mean token F1:** lexical overlap between the generated answer and reference answer. It combines token precision and recall.
- **Retrieval hit rate:** percentage of questions for which at least one expected source appears in the retrieved top-k results.

These are intentionally simple baseline metrics. Token F1 does not understand paraphrases and retrieval hit rate does not prove that the retrieved passage was used correctly. For a more rigorous evaluation, add human review, semantic similarity, faithfulness checks, and a larger held-out dataset.

## Run tests

```bash
pytest -q
```

## Project structure

```text
documind-ai/
├── app.py
├── rag.py
├── evaluate.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── eval_questions.jsonl
│   └── sample_docs/
│       ├── rag_basics.txt
│       └── evaluation_notes.txt
└── tests/
    └── test_rag.py
```

## Configuration

The defaults are:
- Embedding model: `text-embedding-3-small`
- Chat model: `gpt-4o-mini`
- Chunk size: 900 characters
- Chunk overlap: 150 characters
- Retrieval: top 4 chunks

You can change the model names and chunking settings in `rag.py`.

## Limitations

- The vector index is stored in memory and is rebuilt when the app restarts.
- PDF extraction works best on text-based PDFs; scanned PDFs need OCR.
- The evaluation set is a tiny example, not a benchmark.
- API usage may incur charges according to your OpenAI account and model pricing.

## Future improvements

- Persist vectors with FAISS or Chroma.
- Add OCR for scanned PDFs.
- Add metadata filters and document-level citations.
- Expand the evaluation set and track experiments.
- Add Docker deployment and CI with GitHub Actions.

## License

MIT — add a `LICENSE` file if you plan to distribute this project publicly.
