"""
RAG Pipeline - Main orchestration logic optimized for scientific research
"""

from typing import List, Dict
import torch
from sentence_transformers import CrossEncoder
from vector_store import VectorStore
from llm_client import LLMClient
from document_processor import DocumentProcessor
import config


class RAGPipeline:
    """Main RAG pipeline optimized for scientific research"""

    def __init__(self):
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
        self.document_processor = DocumentProcessor()
        # Cross-encoder for reranking
        print("Loading Cross-Encoder for reranking...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device
        )

    def ingest_document(self, file_path: str, metadata: Dict = None) -> Dict:
        """Process and ingest a document with scientific awareness"""
        try:
            # Extract text and page metadata
            pages = self.document_processor.extract_text_with_metadata(file_path)

            # Scientific Chunking
            chunks_with_meta = self.document_processor.chunk_scientific_text(
                pages, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
            )

            # Prepare metadata and texts
            texts = [c["text"] for c in chunks_with_meta]
            final_metadatas = []
            for c in chunks_with_meta:
                m = metadata.copy() if metadata else {}
                m.update(c["metadata"])
                m["source"] = file_path
                final_metadatas.append(m)

            # Add to vector store (Hybrid)
            self.vector_store.add_documents(texts, metadatas=final_metadatas)

            return {
                "success": True,
                "chunks": len(texts),
                "message": f"Successfully ingested document with {len(texts)} scientific chunks",
            }
        except Exception as e:
            return {"success": False, "message": f"Error ingesting document: {str(e)}"}

    def _expand_query(self, question: str) -> List[str]:
        """Simple query expansion for technical terms (could be improved with LLM)"""
        # For now, just return the original. LLM-based expansion could be added here.
        return [question]

    def query(self, question: str, top_k: int = None) -> Dict:
        """Query the RAG system with Hybrid Search and Reranking"""
        print(f"\n[Pipeline] Starting query process for: '{question}'")
        top_k = top_k or config.TOP_K_RESULTS

        # 1. Detect structural intent
        section_intent = None
        for pattern in [
            "Impact Statement",
            "Introduction",
            "Methods",
            "Results",
            "Discussion",
            "Conclusion",
            "Ethics",
        ]:
            if pattern.lower() in question.lower():
                section_intent = pattern
                break

        if section_intent:
            print(f"[Pipeline] Section intent detected: {section_intent}")
        else:
            print("[Pipeline] No specific section intent detected.")

        # 2. Query Expansion
        queries = self._expand_query(question)
        if section_intent:
            queries.append(f"{section_intent} {question}")
        print(f"[Pipeline] Expanded into {len(queries)} queries for retrieval.")

        # 3. Retrieve (Hybrid Search)
        all_retrieved = []
        for i, q in enumerate(queries):
            print(
                f"[Pipeline] Executing hybrid retrieval for query {i + 1}/{len(queries)}..."
            )
            results = self.vector_store.search(q, top_k=top_k * 4)
            if section_intent:
                for res in results:
                    meta = res.get("metadata", {})
                    if section_intent.lower() in str(meta.get("section", "")).lower():
                        res["rrf_score"] = res.get("rrf_score", 0) + 1.0
            all_retrieved.extend(results)

        # Deduplicate results
        seen = set()
        unique_retrieved = []
        all_retrieved.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)

        for doc in all_retrieved:
            key = doc["text"][:100]
            if key not in seen:
                unique_retrieved.append(doc)
                seen.add(key)

        print(
            f"[Pipeline] Total unique documents retrieved before reranking: {len(unique_retrieved)}"
        )

        # 4. Rerank with Cross-Encoder
        if unique_retrieved:
            print(
                f"[Pipeline] Reranking {len(unique_retrieved)} documents using Cross-Encoder..."
            )
            pairs = [[question, doc["text"]] for doc in unique_retrieved]
            scores = self.reranker.predict(pairs)

            for i, score in enumerate(scores):
                if (
                    section_intent
                    and section_intent.lower()
                    in str(
                        unique_retrieved[i].get("metadata", {}).get("section", "")
                    ).lower()
                ):
                    unique_retrieved[i]["rerank_score"] = float(score) + 2.0
                else:
                    unique_retrieved[i]["rerank_score"] = float(score)

            unique_retrieved.sort(key=lambda x: x["rerank_score"], reverse=True)
            final_docs = unique_retrieved[:top_k]
            print(
                f"[Pipeline] Top {len(final_docs)} documents selected after reranking."
            )
        else:
            print("[Pipeline] No documents retrieved to rerank.")
            final_docs = []

        # 5. Generate response
        print(
            "[Pipeline] Sending prompt and context to LLM for final response generation..."
        )
        response = self.llm_client.generate(question, context=final_docs)

        print(f"[Pipeline] Query process complete. {len(final_docs)} sources used.")
        print("Response: ", response)
        return {
            "question": question,
            "answer": response,
            "sources": final_docs,
            "num_sources": len(final_docs),
        }

    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            "total_documents": self.vector_store.get_collection_count(),
            "model": self.llm_client.model_name,
            "embedding_model": config.EMBEDDING_MODEL,
        }

    def clear_database(self):
        """Clear all documents from the vector store"""
        self.vector_store.delete_collection()
