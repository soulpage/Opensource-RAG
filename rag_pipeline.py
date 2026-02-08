"""
RAG Pipeline - Main orchestration logic
"""
from typing import List, Dict, Optional
from vector_store import VectorStore
from llm_client import LLMClient
from document_processor import DocumentProcessor
import config


class RAGPipeline:
    """Main RAG pipeline that orchestrates retrieval and generation"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
        self.document_processor = DocumentProcessor()
    
    def ingest_document(self, file_path: str, metadata: Dict = None) -> Dict:
        """Process and ingest a document into the vector store"""
        try:
            # Extract text
            text = self.document_processor.extract_text(file_path)
            
            # Chunk text
            chunks = self.document_processor.chunk_text(
                text,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )
            
            # Prepare metadata
            doc_metadata = metadata or {}
            doc_metadata['source'] = file_path
            metadatas = [doc_metadata] * len(chunks)
            
            # Add to vector store
            self.vector_store.add_documents(chunks, metadatas=metadatas)
            
            return {
                'success': True,
                'chunks': len(chunks),
                'message': f'Successfully ingested document with {len(chunks)} chunks'
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Error ingesting document: {str(e)}'
            }
    
    def ingest_text(self, text: str, metadata: Dict = None) -> Dict:
        """Ingest raw text into the vector store"""
        try:
            # Chunk text
            chunks = self.document_processor.chunk_text(
                text,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )
            
            # Prepare metadata
            doc_metadata = metadata or {}
            metadatas = [doc_metadata] * len(chunks)
            
            # Add to vector store
            self.vector_store.add_documents(chunks, metadatas=metadatas)
            
            return {
                'success': True,
                'chunks': len(chunks),
                'message': f'Successfully ingested text with {len(chunks)} chunks'
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Error ingesting text: {str(e)}'
            }
    
    def query(self, question: str, top_k: int = None) -> Dict:
        """Query the RAG system"""
        top_k = top_k or config.TOP_K_RESULTS
        
        # Retrieve relevant documents
        retrieved_docs = self.vector_store.search(question, top_k=top_k)
        
        # Generate response
        response = self.llm_client.generate(question, context=retrieved_docs)
        
        return {
            'question': question,
            'answer': response,
            'sources': retrieved_docs,
            'num_sources': len(retrieved_docs)
        }
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            'total_documents': self.vector_store.get_collection_count(),
            'model': self.llm_client.model_name,
            'embedding_model': config.EMBEDDING_MODEL
        }
    
    def clear_database(self):
        """Clear all documents from the vector store"""
        self.vector_store.delete_collection()

