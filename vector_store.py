"""
Vector database management using ChromaDB (NO ONNX)
"""

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from typing import List, Dict
import config
import pickle
import os
from rank_bm25 import BM25Okapi


class VectorStore:
    """Manages vector database operations with Hybrid Search (Dense + Sparse)"""

    def __init__(self):
        # Use SentenceTransformers THROUGH Chroma
        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.EMBEDDING_MODEL
            )
        )

        self.client = chromadb.PersistentClient(
            path=config.VECTOR_DB_PATH, settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self._get_or_create_collection()
        self.bm25_path = os.path.join(config.VECTOR_DB_PATH, "bm25_index.pkl")
        self.bm25 = None
        self.bm25_docs = []
        self.bm25_metadatas = []
        self._load_bm25()

    def _get_or_create_collection(self):
        """Get existing collection or create a new one"""
        try:
            collection = self.client.get_collection(
                name=config.COLLECTION_NAME,
                embedding_function=self.embedding_function,
            )
        except Exception:
            collection = self.client.create_collection(
                name=config.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
                embedding_function=self.embedding_function,
            )
        return collection

    def _load_bm25(self):
        """Load BM25 index and documents from disk"""
        if os.path.exists(self.bm25_path):
            try:
                with open(self.bm25_path, "rb") as f:
                    data = pickle.load(f)
                    self.bm25_docs = data.get("docs", [])
                    self.bm25_metadatas = data.get("metadatas", [])
                    if self.bm25_docs:
                        tokenized_corpus = [
                            doc.lower().split() for doc in self.bm25_docs
                        ]
                        self.bm25 = BM25Okapi(tokenized_corpus)
            except Exception as e:
                print(f"Error loading BM25 index: {e}")

    def _save_bm25(self):
        """Save BM25 documents to disk"""
        os.makedirs(os.path.dirname(self.bm25_path), exist_ok=True)
        with open(self.bm25_path, "wb") as f:
            pickle.dump({"docs": self.bm25_docs, "metadatas": self.bm25_metadatas}, f)

    def add_documents(
        self, texts: List[str], metadatas: List[Dict] = None, ids: List[str] = None
    ):
        """Add documents to both Chroma and BM25 index"""
        if not texts:
            return

        if metadatas is None:
            metadatas = [{}] * len(texts)

        if ids is None:
            ids = [
                f"doc_{len(self.bm25_docs) + i}_{hash(text)}"
                for i, text in enumerate(texts)
            ]

        # Add to Chroma
        self.collection.add(documents=texts, metadatas=metadatas, ids=ids)

        # Update BM25
        self.bm25_docs.extend(texts)
        self.bm25_metadatas.extend(metadatas)

        tokenized_corpus = [doc.lower().split() for doc in self.bm25_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._save_bm25()

    def search(self, query: str, top_k: int = None) -> List[Dict]:
        """Hybrid Search combining Dense (Chroma) and Sparse (BM25) results"""
        top_k = top_k or config.TOP_K_RESULTS

        # 1. Dense Search (Chroma)
        print(f"  [Retrieval] Starting Dense search for: '{query[:50]}...'")
        dense_results = self.collection.query(query_texts=[query], n_results=top_k * 2)
        dense_hits = []
        if dense_results["documents"] and len(dense_results["documents"][0]) > 0:
            for i in range(len(dense_results["documents"][0])):
                dense_hits.append(
                    {
                        "text": dense_results["documents"][0][i],
                        "metadata": dense_results["metadatas"][0][i]
                        if dense_results["metadatas"]
                        else {},
                        "id": dense_results["ids"][0][i],
                        "distance": dense_results["distances"][0][i]
                        if dense_results.get("distances")
                        else None,
                    }
                )
        print(f"  [Retrieval] Dense search returned {len(dense_hits)} hits.")

        # 2. Sparse Search (BM25)
        sparse_hits = []
        if self.bm25:
            print(f"  [Retrieval] Starting Sparse (BM25) search for: '{query[:50]}...'")
            tokenized_query = query.lower().split()
            # Get scores and sort indices
            scores = self.bm25.get_scores(tokenized_query)
            import numpy as np

            top_n_indices = np.argsort(scores)[::-1][: top_k * 2]

            for idx in top_n_indices:
                if scores[idx] > 0:
                    sparse_hits.append(
                        {
                            "text": self.bm25_docs[idx],
                            "metadata": self.bm25_metadatas[idx],
                            "id": f"bm25_{idx}",
                        }
                    )
            print(f"  [Retrieval] Sparse search returned {len(sparse_hits)} hits.")

        # 3. Reciprocal Rank Fusion (RRF)
        print(
            f"  [Retrieval] Fusing {len(dense_hits)} dense and {len(sparse_hits)} sparse hits using RRF..."
        )
        return self._reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_n=top_k)

    def _reciprocal_rank_fusion(
        self,
        dense_hits: List[Dict],
        sparse_hits: List[Dict],
        k: int = 60,
        top_n: int = 3,
    ) -> List[Dict]:
        """Combine results using Reciprocal Rank Fusion"""
        scores = {}

        # Helper to identify same document content
        def get_doc_key(hit):
            return hit["text"][
                :100
            ]  # Use prefix of text as crude key for deduplication

        for rank, hit in enumerate(dense_hits):
            key = get_doc_key(hit)
            scores[key] = scores.get(key, 0) + 1.0 / (rank + k)
            if key not in scores:  # Store first hit for metadata
                scores[f"{key}_hit"] = hit
            elif f"{key}_hit" not in scores:
                scores[f"{key}_hit"] = hit

        for rank, hit in enumerate(sparse_hits):
            key = get_doc_key(hit)
            scores[key] = scores.get(key, 0) + 1.0 / (rank + k)
            if f"{key}_hit" not in scores:
                scores[f"{key}_hit"] = hit

        # Sort by RRF score
        sorted_keys = sorted(
            [key for key in scores.keys() if not key.endswith("_hit")],
            key=lambda x: scores[x],
            reverse=True,
        )

        results = []
        for key in sorted_keys[:top_n]:
            hit = scores[f"{key}_hit"]
            hit["rrf_score"] = scores[key]
            results.append(hit)

        return results

    def delete_collection(self):
        try:
            self.client.delete_collection(name=config.COLLECTION_NAME)
            self.collection = self._get_or_create_collection()
            if os.path.exists(self.bm25_path):
                os.remove(self.bm25_path)
            self.bm25 = None
            self.bm25_docs = []
            self.bm25_metadatas = []
        except Exception as e:
            print(f"Error deleting collection: {e}")

    def get_collection_count(self) -> int:
        return self.collection.count()
