from qdrant_client import QdrantClient
from qdrant_client.http import models
import ollama
from uuid import uuid4
import streamlit as st
from .vector_store import VectorStore

class QdrantStore(VectorStore):
    def __init__(self, host="localhost", port=6333):
        try:
            self.client = QdrantClient(host=host, port=port)
        except Exception:
            self.client = None

    def health_check(self):
        """Check if Qdrant is accessible"""
        if not self.client:
            return False
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def setup_collection(self, collection_name, embedding_dim):
        if not self.client: return False
        try:
            if self.client.collection_exists(collection_name):
                self.client.delete_collection(collection_name)
            
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=embedding_dim, distance=models.Distance.COSINE),
            )
            return True
        except Exception:
            return False

    def index_documents(self, collection_name, chunks, model_name):
        points = []
        progress_bar = st.progress(0, text="Embedding documents...")
        
        for idx, chunk in enumerate(chunks):
            embedding = ollama.embeddings(model=model_name, prompt=chunk)['embedding']
            points.append(models.PointStruct(
                id=str(uuid4()),
                vector=embedding,
                payload={"text": chunk}
            ))
            progress_bar.progress((idx + 1) / len(chunks))
            
        self.client.upsert(collection_name=collection_name, points=points)
        progress_bar.empty()

    def retrieve_context(self, collection_name, query, model_name, top_k=15):
        query_emb = ollama.embeddings(model=model_name, prompt=query)['embedding']
        results = self.client.query_points(
            collection_name=collection_name,
            query=query_emb,
            limit=top_k
        )
        return [hit.payload['text'] for hit in results.points]
        
    def cleanup(self, session_id):
        if not self.client: return
        try:
            old_collection = f"collection_{session_id}"
            if self.client.collection_exists(old_collection):
                self.client.delete_collection(old_collection)
        except Exception:
            pass