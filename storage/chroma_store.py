import ollama
import streamlit as st
from uuid import uuid4
from .vector_store import VectorStore

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

class ChromaStore(VectorStore):
    def __init__(self, persist_directory="./chroma_db"):
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB not installed. Install with: pip install chromadb")
        
        try:
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            self.persist_directory = persist_directory
        except Exception as e:
            raise ConnectionError(f"Failed to initialize ChromaDB: {e}")

    def health_check(self):
        """Check if ChromaDB is accessible"""
        try:
            self.client.heartbeat()
            return True
        except Exception:
            return False

    def setup_collection(self, collection_name, embedding_dim):
        try:
            # Delete existing collection if it exists
            try:
                self.client.delete_collection(name=collection_name)
            except Exception:
                pass
            
            # Create new collection
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            return True
        except Exception:
            return False

    def index_documents(self, collection_name, chunks, model_name):
        self.collection = self.client.get_collection(name=collection_name)
        progress_bar = st.progress(0, text="Embedding documents...")
        
        ids = []
        embeddings = []
        documents = []
        
        for idx, chunk in enumerate(chunks):
            embedding = ollama.embeddings(model=model_name, prompt=chunk)['embedding']
            ids.append(str(uuid4()))
            embeddings.append(embedding)
            documents.append(chunk)
            progress_bar.progress((idx + 1) / len(chunks))
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents
        )
        progress_bar.empty()

    def retrieve_context(self, collection_name, query, model_name, top_k=15):
        self.collection = self.client.get_collection(name=collection_name)
        query_emb = ollama.embeddings(model=model_name, prompt=query)['embedding']
        
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k
        )
        
        return results['documents'][0] if results['documents'] else []
        
    def cleanup(self, session_id):
        try:
            collection_name = f"collection_{session_id}"
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass