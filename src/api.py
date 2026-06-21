from fastapi import FastAPI
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer

from data_loader import load_documents
from retriever import load_index, search
from reranker import ReRanker


app = FastAPI(
    title="Deep Learning Search Ranking System"
)


class SearchRequest(BaseModel):
    query: str


print("Loading Documents...")

documents = load_documents(
    "../data/train.csv"
)

documents = documents[:10000]


print("Loading Embedding Model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


print("Loading FAISS Index...")

faiss_index = load_index(
    "../models/faiss_index.bin"
)


print("Loading ReRanker...")

reranker = ReRanker()


@app.get("/")
def home():

    return {
        "message": "Deep Learning Search Ranking System Running"
    }


@app.post("/search")
def search_documents(
    request: SearchRequest
):

    retrieved_docs = search(
        query=request.query,
        model=embedding_model,
        index=faiss_index,
        documents=documents,
        top_k=20
    )

    ranked_docs = reranker.rerank(
        query=request.query,
        documents=retrieved_docs,
        top_k=5
    )

    results = []

    for document, score in ranked_docs:

        results.append(
            {
                "score": float(score),
                "document": document
            }
        )

    return {
        "query": request.query,
        "results": results
    }