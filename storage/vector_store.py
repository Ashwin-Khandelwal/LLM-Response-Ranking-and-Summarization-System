from abc import ABC, abstractmethod

class VectorStore(ABC):
    @abstractmethod
    def index_documents(self, collection_name, chunks, model_name):
        pass

    @abstractmethod
    def retrieve_context(self, collection_name, query, model_name, top_k):
        pass
    
    @abstractmethod
    def cleanup(self, session_id):
        pass