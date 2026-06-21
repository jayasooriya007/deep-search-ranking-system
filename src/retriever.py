import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

def load_embeddings(path):
    embeddings = np.load(path)
    return embeddings

def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype('float32'))
    return index

def save_index(index,path):
    faiss.write_index(index,path)

def load_index(path):
    index = faiss.read_index(path)
    return index

def search(
        query,
        model,
        index,
        documents,
        top_k = 5
):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    distances,indices = index.search(
        query_embedding.astype('float32'),
        top_k
    )

    results = []
    for idx in indices[0]:
        results.append(documents[idx])
    return results
