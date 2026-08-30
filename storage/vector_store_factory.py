from storage.qdrant_store import QdrantStore
from storage.chroma_store import ChromaStore
from storage.faiss_store import FAISSStore

class VectorStoreFactory:
    """Factory class to create vector store instances based on user selection"""
    
    @staticmethod
    def create_store(db_type, **kwargs):
        """
        Create and return a vector store instance
        
        Args:
            db_type: String indicating the database type ('Qdrant', 'Chroma', 'FAISS')
            **kwargs: Additional configuration parameters for the specific database
            
        Returns:
            VectorStore instance
        """
        if db_type == 'Qdrant':
            host = kwargs.get('host', 'localhost')
            port = kwargs.get('port', 6333)
            return QdrantStore(host=host, port=port)
        
        elif db_type == 'Chroma':
            persist_directory = kwargs.get('persist_directory', './chroma_db')
            return ChromaStore(persist_directory=persist_directory)
        
        elif db_type == 'FAISS':
            index_path = kwargs.get('index_path', './faiss_index')
            return FAISSStore(index_path=index_path)
        
        else:
            raise ValueError(f"Unsupported vector database type: {db_type}")
    
    @staticmethod
    def get_available_stores():
        """Return list of available vector store types"""
        return ['Qdrant', 'Chroma', 'FAISS']
    
    @staticmethod
    def check_store_health(db_type, **kwargs):
        """
        Check if a vector store is available and healthy
        
        Args:
            db_type: String indicating the database type
            **kwargs: Configuration parameters
            
        Returns:
            Boolean indicating health status
        """
        try:
            store = VectorStoreFactory.create_store(db_type, **kwargs)
            return store.health_check()
        except Exception:
            return False