import time
from typing import List, Dict, Any, Tuple, Optional
from database import EmbeddingService, FAISSVectorStore
from logger import logger, RequestTimer, log_metric
from config import settings

class RetrievalService:
    """
    Coordinates query embedding and vector database searches.
    Includes simulated access control and metric logging.
    """
    def __init__(self, vector_store: Optional[FAISSVectorStore] = None):
        self.embedding_service = EmbeddingService()
        self.vector_store = vector_store or FAISSVectorStore()

    def retrieve(self, query: str, top_k: int = settings.TOP_K, department: Optional[str] = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        Main retrieval logic:
        1. Embed the query.
        2. Query the vector store.
        3. Log retrieval performance.
        """
        logger.info(f"Retrieval initiated for query: '{query}' (Dept: {department})")
        
        with RequestTimer("retrieval", query=query) as timer:
            # Step 1: Embed Query
            query_embedding = self.embedding_service.embed_query(query)
            
            # Step 2: Search Vector Store with Simulated Access Control
            results = self.vector_store.similarity_search(
                query_embedding=query_embedding,
                top_k=top_k,
                department_filter=department
            )
            
            # Log metrics for retrieval scores
            if results:
                highest_score = results[0][1]
                average_score = sum(score for _, score in results) / len(results)
                log_metric("retrieval_highest_score", highest_score, {"query": query})
                log_metric("retrieval_average_score", average_score, {"query": query})
                logger.info(f"Retrieved {len(results)} chunks. Highest similarity score: {highest_score:.4f}")
            else:
                log_metric("retrieval_highest_score", 0.0, {"query": query})
                logger.warning("No relevant chunks found for the query.")
                
            return results
