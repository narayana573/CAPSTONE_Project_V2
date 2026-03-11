# 🤖 Multi-Agent Automated Testing System
### Ollama (qwen2.5-coder) · EmbeddingGemma · Playwright JavaScript · LangGraph

```
PDF ──► Agent A (RAG Extractor) ──► Agent B (JS Developer) ◄──► Agent C (Critic)
                                           │                           │
                                           └──── up to 5 iterations ──┘
                                                       │
                                               output/tests/*.spec.js
```

---

## Architecture

| Component | Technology |
|-----------|-----------|
| Orchestrator | LangGraph state machine |
| LLM Brain | Ollama · `qwen2.5-coder:latest` (100 % local) |
| Embeddings | EmbeddingGemma via HuggingFace (`sentence-transformers`) |
| Vector Store | FAISS (local, persisted to `.faiss_store/`) |
| PDF Parser | LangChain `PyPDFLoader` |
| Generated Tests | **Playwright JavaScript** (ES Modules, POM pattern) |

---

## Prerequisites

### 1. Ollama (Windows)
```powershell
# Download from https://ollama.com/download and install
# Then pull the coding model:
ollama pull qwen2.5-coder:latest

# Verify it runs:
ollama run qwen2.5-coder:latest "Write hello world in JS"

# Start server (runs in background):
ollama serve
```
> Your model weights are at: `C:\Users\Surya\.ollama\models`

### 2. Python environment
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Node.js (for running the generated tests)
```powershell
# Inside the output/ directory after generation:
cd output
npm install
npx playwright install chromium
```

---

## Running the Pipeline

```powershell
# Activate venv first
.venv\Scripts\activate

# Copy and configure env
copy .env.example .env
# Edit .env: set APP_BASE_URL to your application's URL

# Run!
python main.py path\to\requirements.pdf --output output
```

The pipeline will:
1. Embed your PDF into FAISS using EmbeddingGemma
2. Agent A extracts scenarios → `output/scenarios.json`
3. Agent B generates Playwright JS → `output/tests/`
4. Agent C reviews and loops back up to 5× until score ≥ 85

---

## Running Generated Tests

```powershell
cd output
npm install
npx playwright install chromium

# Run all tests
npm test

# Run with browser visible
npm run test:headed

# Open interactive UI
npm run test:ui
```

---

## Output Structure

```
output/
├── scenarios.json              ← Agent A: structured testable scenarios
├── KNOWN_ISSUES.md             ← Only if max_attempts reached
├── playwright.config.js        ← Agent B: Playwright config
├── package.json                ← npm dependencies
├── pages/
│   ├── BasePage.js             ← Base POM class
│   └── LoginPage.js            ← One class per feature page
└── tests/
    ├── auth.spec.js            ← One spec file per feature group
    └── checkout.spec.js
```

---

## Feedback Loop Detail

```
Agent B generates JS code
         │
         ▼
Agent C scores (0-100) and checks:
  ✗ Hallucinations (invented elements not in requirements)
  ✗ Coverage (missing scenario IDs)
  ✗ Correctness (missing await, wrong selectors, no assertions)
  ✗ Style (no POM, hardcoded timeouts)
         │
   score ≥ 85 &          any critical/major issue?
   no critical? ──NO──► attempt < 5?  ──YES──► Fix report → Agent B
         │                              NO ──► KNOWN_ISSUES.md
        YES
         │
       DONE ✅
```

---

## Switching to Full EmbeddingGemma

```ini
# In .env:
EMBEDDING_MODEL=google/gemma-2-2b-it
HUGGINGFACE_TOKEN=hf_your_token_here
```
Requires accepting the Gemma licence on huggingface.co and ~5 GB disk space.
The fallback `all-MiniLM-L6-v2` works great for most requirements PDFs.