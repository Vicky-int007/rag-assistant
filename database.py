import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from sentence_transformers import SentenceTransformer
from logger import logger, RequestTimer
from config import settings

class EmbeddingService:
    """
    Handles local embedding generation using sentence-transformers.
    """
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL_NAME):
        logger.info(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully.")

    def embed_chunks(self, texts: List[str]) -> np.ndarray:
        """Generates L2-normalized embeddings for a list of texts."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)  # all-MiniLM-L6-v2 has 384 dims
        
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        # L2 Normalize for Cosine Similarity using Inner Product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / np.maximum(norms, 1e-12)
        return normalized_embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generates L2-normalized embedding for a single query."""
        embedding = self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)
        norm = np.linalg.norm(embedding)
        normalized_embedding = embedding / max(norm, 1e-12)
        return normalized_embedding.astype(np.float32)

class VectorStoreInterface:
    """
    Abstract interface defining the Vector Store methods.
    Allows easy swapping to Amazon OpenSearch Service.
    """
    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        raise NotImplementedError

    def similarity_search(self, query_embedding: np.ndarray, top_k: int, department_filter: Optional[str] = None) -> List[Tuple[Dict[str, Any], float]]:
        raise NotImplementedError

    def delete_document_chunks(self, source_doc: str):
        raise NotImplementedError

class FAISSVectorStore(VectorStoreInterface):
    """
    FAISS-based local Vector Store that preserves chunk metadata and supports
    incremental updates and cosine similarity searches.
    """
    def __init__(self, save_dir: Path = settings.VECTOR_DB_DIR):
        self.save_dir = save_dir
        self.index_path = save_dir / "faiss.index"
        self.store_path = save_dir / "store.pkl"
        
        self.dimension = 384  # Dimension of all-MiniLM-L6-v2
        self.index = faiss.IndexFlatIP(self.dimension)
        
        # In-memory document and embedding cache
        self.documents: List[Dict[str, Any]] = []
        self.embeddings_list: List[np.ndarray] = []
        
        # Load index and store if they exist
        self.load()

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """Appends documents and embeddings to the store and rebuilds FAISS index."""
        if len(documents) != len(embeddings):
            raise ValueError("Length of documents and embeddings must match.")
            
        if len(documents) == 0:
            return

        self.documents.extend(documents)
        for emb in embeddings:
            self.embeddings_list.append(emb)
            
        self.rebuild_index()
        self.save()

    def rebuild_index(self):
        """Rebuilds the FAISS index using cached embeddings."""
        self.index = faiss.IndexFlatIP(self.dimension)
        if self.embeddings_list:
            embeddings_matrix = np.vstack(self.embeddings_list).astype(np.float32)
            self.index.add(embeddings_matrix)
            logger.info(f"Rebuilt FAISS index with {len(self.embeddings_list)} chunks.")

    def delete_document_chunks(self, source_doc: str):
        """Deletes all chunks associated with a source document."""
        initial_count = len(self.documents)
        
        # Filter out chunks and embeddings of the deleted document
        filtered_docs = []
        filtered_embeddings = []
        
        for doc, emb in zip(self.documents, self.embeddings_list):
            if doc["metadata"]["source_doc"] != source_doc:
                filtered_docs.append(doc)
                filtered_embeddings.append(emb)
                
        self.documents = filtered_docs
        self.embeddings_list = filtered_embeddings
        
        deleted_count = initial_count - len(self.documents)
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} chunks for document: {source_doc}")
            self.rebuild_index()
            self.save()

    def similarity_search(self, query_embedding: np.ndarray, top_k: int, department_filter: Optional[str] = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        Performs inner product search in FAISS (equivalent to cosine similarity).
        Filters result by department if filter is specified (simulating access control).
        """
        if self.index.ntotal == 0:
            return []

        # FAISS search requires shape (1, dimension)
        query_vector = query_embedding.reshape(1, -1)
        
        # If we have a filter, we might need to retrieve more items initially, 
        # then filter and truncate to top_k.
        retrieve_k = min(self.index.ntotal, top_k * 5 if department_filter else top_k)
        
        # Search index
        scores, indices = self.index.search(query_vector, retrieve_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
                
            doc = self.documents[idx]
            
            # Simulated Access Control: filter by department tag in metadata
            doc_metadata = doc.get("metadata", {})
            doc_dept = doc_metadata.get("department", "").lower()
            
            if department_filter:
                filter_dept = department_filter.lower()
                if doc_dept != "all" and doc_dept != filter_dept:
                    # Skip chunk if user does not belong to the authorized department
                    continue
            
            results.append((doc, float(score)))
            
            if len(results) == top_k:
                break
                
        return results

    def save(self):
        """Persists the FAISS index and the document mappings."""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.store_path, "wb") as f:
            pickle.dump((self.documents, self.embeddings_list), f)
        logger.info(f"Vector store saved to {self.save_dir}")

    def load(self):
        """Loads FAISS index and document mappings from disk."""
        if self.index_path.exists() and self.store_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.store_path, "rb") as f:
                    self.documents, self.embeddings_list = pickle.load(f)
                logger.info(f"Loaded vector store from disk. Total chunks: {len(self.documents)}")
            except Exception as e:
                logger.error(f"Error loading vector store: {e}. Starting fresh.")
                self.index = faiss.IndexFlatIP(self.dimension)
                self.documents = []
                self.embeddings_list = []


class AmazonOpenSearchVectorStore(VectorStoreInterface):
    """
    Illustrative class showing how this system swaps to Amazon OpenSearch 
    with k-NN in a production environment.
    """
    def __init__(self):
        self.host = settings.OPENSEARCH_HOST
        self.index_name = settings.OPENSEARCH_INDEX
        logger.info(f"Production OpenSearch client initialized for host: {self.host}")

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """
        AWS Production Code Sample:
        Bulk indexes documents into Amazon OpenSearch.
        """
        # from opensearchpy import OpenSearch, helpers
        # client = OpenSearch(hosts=[self.host], http_auth=get_aws_auth(), use_ssl=True)
        # actions = []
        # for doc, emb in zip(documents, embeddings):
        #     actions.append({
        #         "_index": self.index_name,
        #         "_source": {
        #             "text": doc["text"],
        #             "vector_field": emb.tolist(),
        #             "metadata": doc["metadata"]
        #         }
        #     })
        # helpers.bulk(client, actions)
        logger.info(f"[PROD-SIMULATION] Indexed {len(documents)} chunks to Amazon OpenSearch index '{self.index_name}'")

    def similarity_search(self, query_embedding: np.ndarray, top_k: int, department_filter: Optional[str] = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        AWS Production Code Sample:
        k-NN search query with filtered elements (Metadata filtering via nested filter queries).
        """
        # search_query = {
        #     "size": top_k,
        #     "query": {
        #         "bool": {
        #             "must": [
        #                 {"knn": {"vector_field": {"vector": query_embedding.tolist(), "k": top_k}}}
        #             ]
        #         }
        #     }
        # }
        # if department_filter:
        #     search_query["query"]["bool"]["filter"] = {
        #         "terms": {"metadata.department.keyword": ["all", department_filter.lower()]}
        #     }
        # response = client.search(body=search_query, index=self.index_name)
        # return [(hit["_source"], hit["_score"]) for hit in response["hits"]["hits"]]
        logger.info(f"[PROD-SIMULATION] Queried Amazon OpenSearch k-NN for query vector.")
        return []

    def delete_document_chunks(self, source_doc: str):
        """
        AWS Production Code Sample:
        Deletes chunks matching source document name.
        """
        # query = {"query": {"term": {"metadata.source_doc.keyword": source_doc}}}
        # client.delete_by_query(index=self.index_name, body=query)
        logger.info(f"[PROD-SIMULATION] Deleted documents where source_doc is '{source_doc}' from Amazon OpenSearch")
