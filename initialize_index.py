from pathlib import Path
from orchestrator import IndexingOrchestrator
from logger import logger

from config import settings

def main():
    logger.info("Initializing baseline indexes for mock documents...")
    orchestrator = IndexingOrchestrator()
    
    # Pre-configure departments for our mock files
    # We will write the initial baseline state with the correct department configurations
    state = orchestrator.load_state()
    
    doc_depts = {
        "hr_policy.txt": "hr",
        "security_playbook.txt": "engineering",
        "financial_report.txt": "finance"
    }
    
    # We run the ingestion manually for these files so we can assign specific departments
    for filename, dept in doc_depts.items():
        file_path = settings.DOCUMENTS_DIR / filename
        if file_path.exists():
            logger.info(f"Indexing {filename} to department '{dept}'")
            orchestrator.index_document(file_path, department=dept)
            
            # Record it in state
            from ingestion import calculate_file_hash
            state[filename] = {
                "hash": calculate_file_hash(file_path),
                "last_modified": file_path.stat().st_mtime,
                "chunks_count": len([d for d in orchestrator.vector_store.documents if d["metadata"]["source_doc"] == filename]),
                "department": dept
            }
            
    orchestrator.save_state(state)
    logger.info("Baseline indexing complete! Vector store initialized and saved.")

if __name__ == "__main__":
    main()
