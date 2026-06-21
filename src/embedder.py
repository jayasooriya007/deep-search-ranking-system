from sentence_transformers import SentenceTransformer
from data_loader import load_documents
import numpy as np

def load_embedding_model():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

def generate_embeddings(model,document):
    embeddings = model.encode(
        document,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings

def save_embeddings(embeddings, file_path):
    np.save(file_path,embeddings)


