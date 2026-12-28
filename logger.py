import time
import logging
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, Any, List

# Create logs directory
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Standard Python logger
logger = logging.getLogger("rag_system")
logger.setLevel(logging.INFO)

# File handler for human-readable logs
file_handler = logging.FileHandler(LOG_DIR / "app.log")
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Structured JSON log path for monitoring metrics
METRICS_FILE = LOG_DIR / "metrics.jsonl"

def log_metric(metric_name: str, value: Any, metadata: Dict[str, Any] = None):
    """
    Logs structured metrics to a JSON Lines file for easy monitoring/aggregation.
    Simulates CloudWatch custom metrics.
    """
    if metadata is None:
        metadata = {}
        
    metric_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "metric_name": metric_name,
        "value": value,
        **metadata
    }
    
    try:
        with open(METRICS_FILE, "a") as f:
            f.write(json.dumps(metric_entry) + "\n")
    except Exception as e:
        logger.error(f"Failed to log metric {metric_name}: {e}")

class RequestTimer:
    """
    Context manager to easily time blocks of code (e.g. retrieval, generation)
    and log metrics automatically.
    """
    def __init__(self, stage_name: str, query: str = None):
        self.stage_name = stage_name
        self.query = query
        self.start_time = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = (time.perf_counter() - self.start_time) * 1000
        status = "SUCCESS" if exc_type is None else "ERROR"
        
        metadata = {
            "status": status,
            "duration_ms": duration_ms
        }
        if self.query:
            metadata["query"] = self.query
        if exc_val:
            metadata["error"] = str(exc_val)
            
        log_metric(f"latency_{self.stage_name}", duration_ms, metadata)
        logger.info(f"Stage '{self.stage_name}' completed in {duration_ms:.2f}ms. Status: {status}")

def get_recent_metrics(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Read the last N metric logs.
    """
    if not METRICS_FILE.exists():
        return []
        
    metrics = []
    try:
        with open(METRICS_FILE, "r") as f:
            # Simple reverse read or read all and take last
            lines = f.readlines()
            for line in lines[-limit:]:
                metrics.append(json.loads(line.strip()))
    except Exception as e:
        logger.error(f"Error reading metrics: {e}")
        
    return metrics
