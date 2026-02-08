"""
Vector database management using ChromaDB
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict
import config
from sentence_transformers import SentenceTransformer


class VectorStore:
    """Manages vector database operations"""
    
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.VECTOR_DB_PATH,
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get existing collection or create a new one"""
        try:
            collection = self.client.get_collection(name=config.COLLECTION_NAME)
        except:
            collection = self.client.create_collection(
                name=config.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        return collection
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None, ids: List[str] = None):
        """Add documents to the vector store"""
        if not texts:
            return
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts).tolist()
        
        # Prepare metadata
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        # Generate IDs if not provided
        if ids is None:
            ids = [f"doc_{i}_{hash(text)}" for i, text in enumerate(texts)]
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
    
    def search(self, query: str, top_k: int = None) -> List[Dict]:
        """Search for similar documents"""
        top_k = top_k or config.TOP_K_RESULTS
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None
                })
        
        return formatted_results
    
    def delete_collection(self):
        """Delete the entire collection"""
        try:
            self.client.delete_collection(name=config.COLLECTION_NAME)
            self.collection = self._get_or_create_collection()
        except Exception as e:
            print(f"Error deleting collection: {e}")
    
    def get_collection_count(self) -> int:
        """Get the number of documents in the collection"""
        return self.collection.count()

