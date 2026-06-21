# Deep Learning Search Ranking System

A semantic search engine built using Sentence Transformers, FAISS, FastAPI, and NLP techniques to retrieve and rank relevant documents from the AG News dataset.

## Features

- Semantic Search using Sentence Transformers
- Fast Vector Search with FAISS
- Two-Stage Retrieval Pipeline
- Query Embedding Generation
- Cosine Similarity Re-Ranking
- FastAPI REST API
- Real-Time Search Results

---

## Tech Stack

- Python
- Sentence Transformers
- FAISS
- FastAPI
- NumPy
- Pandas
- Scikit-Learn

---

## Project Architecture

User Query

↓

Sentence Transformer

↓

Query Embedding

↓

FAISS Vector Search

↓

Top Candidate Documents

↓

Cosine Similarity Re-Ranking

↓

Final Ranked Results

---

## Folder Structure

```text
deep-search-ranking-system/

data/
├── train.csv
└── test.csv

models/
├── embeddings.npy
└── faiss_index.bin

src/
├── data_loader.py
├── embedder.py
├── retriever.py
├── reranker.py
└── api.py

requirements.txt
README.md
.gitignore
```

## How It Works

### 1. Data Loading

Loads news articles from the AG News dataset.

### 2. Embedding Generation

Converts documents into dense vector embeddings using:

```python
all-MiniLM-L6-v2
```

### 3. Vector Indexing

Stores document embeddings in a FAISS index for efficient similarity search.

### 4. Retrieval

Retrieves the top candidate documents using vector similarity.

### 5. Re-Ranking

Uses cosine similarity between the query and retrieved documents to improve ranking quality.

### 6. API

Provides a FastAPI endpoint for real-time semantic search.

---

## Running The Project

### Clone Repository

```bash
git clone <repository-url>
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Generate Embeddings

```bash
python src/embedder.py
```

### Build FAISS Index

```bash
python src/retriever.py
```

### Run API

```bash
cd src

uvicorn api:app --reload
```

---

## API Endpoint

### Search

```http
POST /search
```

Request:

```json
{
  "query": "stock market"
}
```

Response:

```json
{
  "query": "stock market",
  "results": [
    {
      "score": 0.92,
      "document": "Stock market advances..."
    }
  ]
}
```

---

## Dataset

AG News Dataset

Contains news articles from:

- World
- Sports
- Business
- Science & Technology

---

## Future Improvements

- Hybrid Search (BM25 + Semantic Search)
- Cross-Encoder Re-Ranking
- Query Expansion
- Streamlit Frontend
- User Feedback Learning

---

## Author

Jaya Suriya

B.Tech Artificial Intelligence and Data Science