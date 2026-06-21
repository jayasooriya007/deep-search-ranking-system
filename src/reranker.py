from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ReRanker:

    def __init__(self):

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    def rerank(
        self,
        query,
        documents,
        top_k=5
    ):

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        document_embeddings = self.model.encode(
            documents,
            convert_to_numpy=True
        )

        scores = cosine_similarity(
            query_embedding,
            document_embeddings
        )[0]

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return ranked[:top_k]