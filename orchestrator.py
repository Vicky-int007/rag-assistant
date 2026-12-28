import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np

from config import settings
from logger import logger, RequestTimer, log_metric
from ingestion import DocumentParser, SemanticChunker, calculate_file_hash
from database import EmbeddingService, FAISSVectorStore

STATE_FILE = settings.DATA_DIR / "indexing_state.json"

class IndexingOrchestrator:
    """
    Orchestrates the ingestion, chunking, embedding, and indexing of documents.
    Designed as a composable pipeline resembling an AWS Step Functions state machine.
    """
    def __init__(self):
        self.vector_store = FAISSVectorStore()
        self.embedding_service = None  # Lazy load to save memory when not embedding
        self.chunker = SemanticChunker(target_chunk_size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP)

    def _lazy_init_embedding_service(self):
        if self.embedding_service is None:
            self.embedding_service = EmbeddingService()

    def load_state(self) -> Dict[str, Dict[str, Any]]:
        """Loads indexer state tracking file MD5 hashes."""
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load indexing state: {e}. Starting with empty state.")
        return {}

    def save_state(self, state: Dict[str, Dict[str, Any]]):
        """Saves indexer state."""
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save indexing state: {e}")

    # --- Composable Pipeline Stages (AWS Step Functions Mocked Workflow) ---

    def stage_ingest(self, file_path: Path) -> List[Dict[str, Any]]:
        """Stage 1: Extract text from file."""
        with RequestTimer("stage_ingest"):
            pages_content = DocumentParser.extract_content(file_path)
            if not pages_content:
                raise ValueError(f"No text extracted from file: {file_path.name}")
            return pages_content

    def stage_chunk(self, pages_content: List[Dict[str, Any]], filename: str) -> List[Dict[str, Any]]:
        """Stage 2: Split text into semantic chunks."""
        with RequestTimer("stage_chunk"):
            chunks = self.chunker.create_chunks(pages_content, source_doc=filename)
            logger.info(f"Split document '{filename}' into {len(chunks)} chunks.")
            return chunks

    def stage_embed(self, chunks: List[Dict[str, Any]]) -> np.ndarray:
        """Stage 3: Generate vector embeddings for text chunks."""
        self._lazy_init_embedding_service()
        with RequestTimer("stage_embed"):
            texts = [c["text"] for c in chunks]
            embeddings = self.embedding_service.embed_chunks(texts)
            return embeddings

    def stage_index(self, filename: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        """Stage 4: Write chunks and embeddings to the Vector Database."""
        with RequestTimer("stage_index"):
            # Clean up old chunks for this document if any exist
            self.vector_store.delete_document_chunks(filename)
            # Add new chunks
            self.vector_store.add_documents(chunks, embeddings)

    # --- Orchestrator Control Loop ---

    def index_document(self, file_path: Path, department: str = "all") -> int:
        """
        Runs a single document through the ingestion pipeline.
        Similar to triggering a Step Function execution.
        """
        filename = file_path.name
        logger.info(f"Starting pipeline execution for: {filename}")
        
        try:
            # Step 1: Ingest
            pages_content = self.stage_ingest(file_path)
            
            # Step 2: Chunk
            chunks = self.stage_chunk(pages_content, filename)
            
            # Inject department into metadata for simulated access control filtering
            for chunk in chunks:
                chunk["metadata"]["department"] = department
            
            # Step 3: Embed
            embeddings = self.stage_embed(chunks)
            
            # Step 4: Index
            self.stage_index(filename, chunks, embeddings)
            
            logger.info(f"Pipeline execution successful for: {filename}. Indexed {len(chunks)} chunks.")
            log_metric("document_index_success", 1, {"filename": filename, "chunks": len(chunks)})
            return len(chunks)
            
        except Exception as e:
            logger.error(f"Pipeline execution failed for {filename}: {e}", exc_info=True)
            log_metric("document_index_failure", 1, {"filename": filename, "error": str(e)})
            raise e

    def run_incremental_sync(self, upload_dir: Path = settings.DOCUMENTS_DIR) -> Dict[str, Any]:
        """
        Scans the upload directory, checking for new/modified files to index,
        and deleting indexes for documents that are no longer present.
        """
        logger.info("Running incremental indexing synchronization...")
        state = self.load_state()
        
        # Scan directory files
        current_files = {}
        for ext in ["*.pdf", "*.txt", "*.docx"]:
            for file_path in upload_dir.glob(ext):
                current_files[file_path.name] = file_path
                
        added_count = 0
        updated_count = 0
        deleted_count = 0
        total_chunks = 0
        
        # Check for new or modified files
        new_state = {}
        for filename, file_path in current_files.items():
            file_hash = calculate_file_hash(file_path)
            last_modified = file_path.stat().st_mtime
            
            existing = state.get(filename)
            
            # Read department from existing state or default to 'all'
            # (In production, the department property would be fetched from database metadata or folder layout)
            department = existing.get("department", "all") if existing else "all"
            
            if not existing:
                # New file
                logger.info(f"Detected new document: {filename}")
                chunks_indexed = self.index_document(file_path, department)
                added_count += 1
                total_chunks += chunks_indexed
            elif existing["hash"] != file_hash:
                # Modified file
                logger.info(f"Detected changes in document: {filename}")
                chunks_indexed = self.index_document(file_path, department)
                updated_count += 1
                total_chunks += chunks_indexed
            else:
                # Unchanged file - retain state
                chunks_indexed = existing.get("chunks_count", 0)
                logger.debug(f"Document unchanged: {filename}")
                
            new_state[filename] = {
                "hash": file_hash,
                "last_modified": last_modified,
                "chunks_count": chunks_indexed,
                "department": department
            }
            
        # Check for deleted files (in state, but no longer in folder)
        for filename in state:
            if filename not in current_files:
                logger.info(f"Document deleted: {filename}")
                self.vector_store.delete_document_chunks(filename)
                deleted_count += 1
                
        self.save_state(new_state)
        
        report = {
            "added": added_count,
            "updated": updated_count,
            "deleted": deleted_count,
            "total_chunks_processed": total_chunks,
            "active_state_documents": len(new_state)
        }
        
        logger.info(f"Incremental indexing sync completed. Report: {report}")
        log_metric("incremental_sync_run", 1, report)
        return report
