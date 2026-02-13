import sys
import os
from rag_pipeline import RAGPipeline


def test_pipeline():
    print("Initializing RAG Pipeline...")
    pipeline = RAGPipeline()
    pipeline.clear_database()

    # Mock scientific text
    scientific_text = """
1. Introduction
Sustainable energy is critical for the future. The transition to renewable sources is guided by the Efficiency Equation η = W/Q.

2. Methods
We used a randomized control trial (RCT) with N=100 participants. The baseline was established using the Miller (2019) protocol.

3. Results
The efficiency improved by 15%. This confirms our hypothesis regarding thermal stability.

4. Discussion
While results are promising, limitations include sample size. Further research is needed.
"""

    print("\nIngesting mock scientific text...")
    result = pipeline.vector_store.add_documents(
        texts=[
            "Sustainable energy is critical for the future. The transition to renewable sources is guided by the Efficiency Equation η = W/Q.",
            "We used a randomized control trial (RCT) with N=100 participants. The baseline was established using the Miller (2019) protocol.",
            "The efficiency improved by 15%. This confirms our hypothesis regarding thermal stability.",
            "While results are promising, limitations include sample size. Further research is needed.",
        ],
        metadatas=[
            {"section": "Introduction", "page": 1, "filename": "test_paper.pdf"},
            {"section": "Methods", "page": 2, "filename": "test_paper.pdf"},
            {"section": "Results", "page": 3, "filename": "test_paper.pdf"},
            {"section": "Discussion", "page": 4, "filename": "test_paper.pdf"},
        ],
    )

    print("\n--- TEST 1: Technical Query (Hybrid Search & Reranking) ---")
    query1 = "What equation is mentioned in the introduction regarding efficiency?"
    response1 = pipeline.query(query1)
    print(f"Question: {query1}")
    print(f"Answer: {response1['answer']}")
    print(f"Sources: {len(response1['sources'])}")
    for s in response1["sources"]:
        print(
            f" - [{s.get('metadata', {}).get('section')}] Score: {s.get('rerank_score', 'N/A')}"
        )

    print("\n--- TEST 2: Grounding & Citations ---")
    query2 = "What protocol was used in the methods section and who is the author?"
    response2 = pipeline.query(query2)
    print(f"Question: {query2}")
    print(f"Answer: {response2['answer']}")

    print("\n--- TEST 3: Hallucination Prevention (Out of Scope) ---")
    query3 = "What is the capital of France?"
    response3 = pipeline.query(query3)
    print(f"Question: {query3}")
    print(f"Answer: {response3['answer']}")


if __name__ == "__main__":
    test_pipeline()
