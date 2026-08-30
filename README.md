# ⚖️ LLM Reranker & Judge

A Streamlit tool that lets a VC analyst run one question against **multiple LLMs** over a set of uploaded documents (pitch decks, theses, memos), then automatically **scores and ranks the resulting answers** using a blend of semantic similarity and LLM-as-judge evaluation - so the analyst spends less time drafting first passes and more time on diligence and founder conversations.

## Origin story

This started as a project during a venture capital internship (2025–Feb 2026). As a first-year analyst, a lot of the job was writing carefully worded investment committee notes and thesis documents - heavy on revisions, light on the actual judgment work the role is supposed to be about. The idea here was to give analysts a faster first draft: feed in the source documents, ask a question, get answers from several models side by side, and have the system itself flag which answer is best grounded in the source material - with a human (and eventually a manager) still reviewing before anything goes out the door.

**Note:** this repo contains only the tool itself. No real deal materials, portfolio company data, or firm-specific information are included - test it with your own or synthetic documents.

## What it does

- **Upload context** - PDFs, Word docs, spreadsheets, CSVs, or text files (pitch decks, memos, financials).
- **Chunk & index** - documents are parsed and split into chunks, then embedded into your choice of vector store: **Qdrant**, **ChromaDB**, or **FAISS**.
- **Multi-model generation** - ask one question, get answers from several locally-served models at once via [Ollama](https://ollama.com), each grounded in the retrieved context (RAG).
- **Dual-track evaluation**:
  - **Semantic ("Math") score** - cosine similarity between each response, the query, and the top-matched source chunks.
  - **LLM-as-judge score** - a separate judge model rates each response for accuracy, hallucination, and coherence against the retrieved context.
  - Scores are combined into a single weighted **Final Score**, with weights adjustable from the sidebar.
- **Compare at a glance** - a sortable results table and a radar chart per model, plus each model's full response and the judge's written rationale.
- **Hardware-aware model picker** - a compatibility check that estimates whether a given local model will fit comfortably in your available RAM/VRAM before you run it.

## How it fits the VC workflow

| Traditional flow | With this tool |
|---|---|
| Analyst reads all decks, drafts an answer, revises repeatedly | Analyst uploads decks, asks the question once |
| One model / one pass, no grounding check | Multiple models answer in parallel, each grounded in the source docs |
| Quality judged only by the analyst's own read | Semantic + LLM-judge scoring surfaces the best-grounded answer first |
| Manager review happens only at the end | (Roadmap) Manager sign-off built into the workflow itself |

## Tech stack

- **UI**: Streamlit
- **LLM inference & embeddings**: Ollama (local, open-weight models)
- **Vector stores**: Qdrant / ChromaDB / FAISS (pluggable via a factory pattern)
- **Document parsing**: `unstructured`, `langchain-text-splitters`
- **Visualization**: Plotly

## Project structure

```
├── app.py                    # Streamlit entry point / UI
├── config.py                 # Constants: quantization sizes, DB options, limits
├── requirements.txt
├── Dockerfile
├── hardware/
│   └── analyzer.py           # Hardware detection + model-fit scoring
├── processing/
│   ├── documents.py          # Upload handling + size validation
│   └── chunking.py           # Document parsing & chunking
├── utils/
│   ├── validation.py         # File size validation
│   └── visualization.py      # Radar chart rendering
├── storage/
│   ├── vector_store.py       # Abstract base class
│   ├── qdrant_store.py
│   ├── chroma_store.py
│   ├── faiss_store.py
│   └── vector_store_factory.py
└── evaluators/
    ├── semantic.py           # Cosine-similarity based scoring
    └── judge.py               # LLM-as-judge scoring
```

## Getting started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- (Optional) [Qdrant](https://qdrant.tech) running locally, if you want the server-based vector store - Chroma and FAISS need no separate server and are the simplest way to try this out.

### 1. Clone and install

```bash
git clone https://github.com/Ashwin-Khandelwal/LLM-Response-Ranking-and-Summarization-System.git
cd LLM-Response-Ranking-and-Summarization-System
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pull the models you want to compare

```bash
ollama pull nomic-embed-text      # or another embedding model
ollama pull llama3                # generation model(s) - pull a few to compare
ollama pull deepseek-r1:14b       # judge model
```

### 3. (Optional) Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```
Skip this if you'd rather use Chroma or FAISS - both work out of the box with no server.

### 4. Run the app

```bash
streamlit run app.py
```
Then open `http://localhost:8501`, upload some documents, pick your models, and ask a question.

### Running with Docker (optional)

```bash
docker build -t llm-reranker-judge .
docker run -p 8501:8501 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  llm-reranker-judge
```
See the comments in the `Dockerfile` for notes on connecting to Ollama/Qdrant running on your host machine.

## Configuration

Sidebar controls let you adjust, per session:
- Chunk size / overlap
- Retrieval top-k
- Generation temperature
- The weighting between semantic score and judge score in the Final Score

Defaults and per-model context limits live in `config.py`.

## Roadmap

- [ ] Support for hosted model APIs (OpenAI, Anthropic, Google, DeepSeek) alongside local Ollama models, for true cross-provider comparison
- [ ] Manager review / approval step - a second-pass sign-off workflow on top of the analyst's chosen answer
- [ ] Persistent history of past queries and evaluations per session/user
- [ ] One-command Docker Compose setup bundling the app + vector store

## License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) - free to use for personal projects, research, study, and by educational, charitable, or public research institutions.

**Commercial or enterprise use** (including use as part of your work at a for-profit company) requires a separate commercial license. Reach out to arrange one - see [LICENSE](./LICENSE) for contact details.

## Author

Built by Ashwin Khandelwal
- LinkedIn: [ashwinkhandelwal](https://www.linkedin.com/in/ashwinkhandelwal/)
- Email: ashwinkhandelwal12@gmail.com
- GitHub: [Ashwin-Khandelwal](https://github.com/Ashwin-Khandelwal)
