import ollama
import streamlit as st
import numpy as np
import pickle
import os
from pathlib import Path
from .vector_store import VectorStore

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

class FAISSStore(VectorStore):
    def __init__(self, index_path="./faiss_index"):
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS not installed. Install with: pip install faiss-cpu")
        
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.documents = {}
        self.collection_name = None

    def health_check(self):
        """Check if FAISS is available"""
        return FAISS_AVAILABLE

    def setup_collection(self, collection_name, embedding_dim):
        try:
            self.collection_name = collection_name
            # Create a new FAISS index with cosine similarity
            self.index = faiss.IndexFlatIP(embedding_dim)  # Inner Product for cosine similarity
            self.documents = {}
            return True
        except Exception:
            return False

    def index_documents(self, collection_name, chunks, model_name):
        self.collection_name = collection_name
        progress_bar = st.progress(0, text="Embedding documents...")
        
        embeddings = []
        
        for idx, chunk in enumerate(chunks):
            embedding = ollama.embeddings(model=model_name, prompt=chunk)['embedding']
            embeddings.append(embedding)
            self.documents[idx] = chunk
            progress_bar.progress((idx + 1) / len(chunks))
        
        # Normalize embeddings for cosine similarity
        embeddings_np = np.array(embeddings, dtype='float32')
        faiss.normalize_L2(embeddings_np)
        
        self.index.add(embeddings_np)
        
        # Save index and documents
        self._save_index()
        progress_bar.empty()

    def retrieve_context(self, collection_name, query, model_name, top_k=15):
        self.collection_name = collection_name
        self._load_index()
        
        query_emb = ollama.embeddings(model=model_name, prompt=query)['embedding']
        query_np = np.array([query_emb], dtype='float32')
        faiss.normalize_L2(query_np)
        
        # Search for top_k nearest neighbors
        distances, indices = self.index.search(query_np, min(top_k, len(self.documents)))
        
        results = []
        for idx in indices[0]:
            if idx != -1 and idx in self.documents:
                results.append(self.documents[idx])
        
        return results
    
    def _save_index(self):
        """Save FAISS index and documents to disk"""
        index_file = self.index_path / f"{self.collection_name}.index"
        docs_file = self.index_path / f"{self.collection_name}.pkl"
        
        faiss.write_index(self.index, str(index_file))
        with open(docs_file, 'wb') as f:
            pickle.dump(self.documents, f)
    
    def _load_index(self):
        """Load FAISS index and documents from disk"""
        index_file = self.index_path / f"{self.collection_name}.index"
        docs_file = self.index_path / f"{self.collection_name}.pkl"
        
        if index_file.exists() and docs_file.exists():
            self.index = faiss.read_index(str(index_file))
            with open(docs_file, 'rb') as f:
                self.documents = pickle.load(f)
        
    def cleanup(self, session_id):
        try:
            collection_name = f"collection_{session_id}"
            index_file = self.index_path / f"{collection_name}.index"
            docs_file = self.index_path / f"{collection_name}.pkl"
            
            if index_file.exists():
                os.remove(index_file)
            if docs_file.exists():
                os.remove(docs_file)
        except Exception:
            pass