# Security Reports RAG

## Project Structure

```
.
├── app.py            # Streamlit web UI
├── embed.py          # Chunks and indexes reports into ChromaDB
├── requirements.txt  # Python dependencies
└── chroma_db/        # Persistent ChromaDB vector store
```

---

## Setup

### Prerequisites

- Python 3.10+
- An OpenAI API key

### 1. Clone the repo

```bash
git clone https://github.com/your-username/security-reports-rag.git
cd security-reports-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```


## Running

### 1. Embed reports into ChromaDB

Place your report JSON files in a `reports/` directory with an `index.json` manifest, then run:

```bash
python embed.py
```

| Flag | Default | Description |
|---|---|---|
| `--reports-dir` | `reports` | Directory containing report JSON files |
| `--index-file` | `index.json` | Path to the report index |
| `--db-dir` | `chroma_db` | ChromaDB storage directory |
| `--reset` | `False` | Wipe and recreate the collection before indexing |

```bash
# Custom paths
python embed.py --reports-dir my_reports --index-file my_index.json

# Re-index from scratch
python embed.py --reset
```

### 2. Run the Streamlit UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Paste your OpenAI API key in the sidebar if not set via environment variable.

---

## Report JSON Format

Each file in `reports/` must follow this structure:

```json
{
  "id": "123456",
  "title": "Stored XSS in profile bio field",
  "url": "https://report.com/reports/123456",
  "program": "example_program",
  "severity": "high",
  "bounty": 500,
  "upvotes": 42,
  "vuln_type": "xss",
  "full_text": "Full report text here..."
}
```