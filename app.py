import streamlit as st
import requests
import os
from pathlib import Path
import pandas as pd
import time

# Config
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Page Layout & Styles
st.set_page_config(
    page_title="Enterprise Knowledge Assistant - RAG Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Glassmorphism Look & feel
st.markdown("""
<style>
    /* Gradient Background for Title */
    .title-text {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .subtitle-text {
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    /* Cards and Badges */
    .metric-card {
        background-color: rgba(59, 130, 246, 0.05);
        border: 1px solid rgba(59, 130, 246, 0.15);
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
    }
    .badge-passed {
        background-color: #d1fae5;
        color: #065f46;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid #10b981;
    }
    .badge-failed {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid #f87171;
    }
    .chat-bubble-user {
        background-color: #f3f4f6;
        border-radius: 15px 15px 0px 15px;
        padding: 12px;
        margin-bottom: 10px;
        max-width: 80%;
        margin-left: auto;
        border: 1px solid #e5e7eb;
    }
    .chat-bubble-bot {
        background-color: #eff6ff;
        border-radius: 15px 15px 15px 0px;
        padding: 12px;
        margin-bottom: 10px;
        max-width: 80%;
        border: 1px solid #bfdbfe;
    }
    .source-tag {
        font-size: 0.75rem;
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 2px 6px;
        border-radius: 4px;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions to talk to FastAPI backend
def get_documents():
    try:
        r = requests.get(f"{API_BASE_URL}/documents")
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []

def delete_document(filename):
    try:
        r = requests.delete(f"{API_BASE_URL}/documents/{filename}")
        return r.status_code == 200
    except Exception:
        return False

def upload_document(file_obj, department):
    try:
        files = {"file": (file_obj.name, file_obj.getvalue(), file_obj.type)}
        data = {"department": department}
        r = requests.post(f"{API_BASE_URL}/ingest/file", files=files, data=data)
        return r.status_code == 200, r.json()
    except Exception as e:
        return False, {"detail": str(e)}

def query_rag(query_text, department, top_k):
    try:
        payload = {"query": query_text, "department": department, "top_k": top_k}
        r = requests.post(f"{API_BASE_URL}/query", json=payload)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        st.error(f"Error querying backend: {e}")
    return None

def get_metrics():
    try:
        r = requests.get(f"{API_BASE_URL}/metrics")
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}

# ----------------- UI Structure -----------------

# Header
st.markdown('<div class="title-text">Enterprise Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Local portfolio demo of a production-ready AWS Retrieval-Augmented Generation pipeline.</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/database.png", width=100)
    st.markdown("### 📥 Document Ingestion")
    
    uploaded_file = st.file_uploader("Upload Knowledge Source", type=["pdf", "txt", "docx"])
    dept_options = ["HR", "Engineering", "Finance", "Legal", "All"]
    ingest_dept = st.selectbox("Assign Department Tag (Access Control)", options=dept_options, index=4)
    
    if st.button("🚀 Process & Index Document", use_container_width=True):
        if uploaded_file is not None:
            with st.spinner("Executing pipeline stages (Ingest ➔ Chunk ➔ Embed ➔ Index)..."):
                success, response = upload_document(uploaded_file, ingest_dept)
                if success:
                    st.success(f"Indexed successfully! {response.get('chunks_indexed')} chunks generated.")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(f"Ingestion failed: {response.get('detail')}")
        else:
            st.warning("Please upload a file first.")
            
    st.markdown("---")
    
    st.markdown("### 🗃️ Active Knowledge Base")
    docs = get_documents()
    if docs:
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**{doc['filename']}**  \n`{doc['department']}` • {doc['chunks_count']} chunks", help="File Name")
            if col2.button("🗑️", key=doc['filename']):
                if delete_document(doc['filename']):
                    st.success(f"Deleted {doc['filename']}")
                    time.sleep(0.5)
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload a document to start.")

# Main Screen Split: Chat area vs Metrics Dashboard
chat_tab, dashboard_tab = st.tabs(["💬 Query Assistant", "📊 Monitoring & AWS Mapping"])

with chat_tab:
    st.markdown("### 🔍 Semantic Search & LLM Generation")
    
    # Options for Retrieval
    col_filter, col_top_k = st.columns([1, 1])
    with col_filter:
        user_dept = st.selectbox(
            "Your Department Profile (Simulated Role for Access Control)",
            options=["Engineering", "HR", "Finance", "Legal", "Visitor"],
            index=0,
            help="Filters chunks: You will only retrieve chunks tagged with your department or 'all'."
        )
    with col_top_k:
        top_k = st.slider("Top-K Retained Chunks", min_value=1, max_value=8, value=3)
        
    # Chat Input
    query_input = st.text_input("Ask a natural language question about the documents:")
    
    if query_input:
        with st.spinner("Processing RAG pipeline..."):
            response = query_rag(query_input, user_dept, top_k)
            
            if response:
                st.markdown("#### 🤖 Assistant Response")
                
                # Confidence gate badge
                is_passed = response["confidence_check"] == "PASSED"
                badge_class = "badge-passed" if is_passed else "badge-failed"
                st.markdown(f"Confidence Gate Status: <span class='{badge_class}'>{response['confidence_check']}</span> (Similarity: {response['max_similarity_score']:.4f})", unsafe_allow_html=True)
                
                st.markdown(f'<div class="chat-bubble-bot">{response["answer"]}</div>', unsafe_allow_html=True)
                
                # Context retrieved
                st.markdown("#### 🔍 Grounding Context Blocks (Top-K Matches)")
                for idx, block in enumerate(response["context_used"]):
                    with st.expander(f"Block {idx+1} | Source: {block['source_doc']} (Page {block['page_number']}) | Dept: {block['department'].upper()}"):
                        st.markdown(f"**Section:** {block['section']}")
                        st.markdown(f"*{block['text']}*")
            else:
                st.error("Could not obtain a response. Is the FastAPI backend running?")

with dashboard_tab:
    st.markdown("### 📊 Live Pipeline Telemetry")
    metrics_data = get_metrics()
    
    if metrics_data:
        aggs = metrics_data.get("aggregates", {})
        
        # Display stat numbers
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Indexed Chunks", aggs.get("total_indexed_chunks", 0))
        with col2:
            avg_score = aggs.get("avg_similarity_score", 0.0)
            st.metric("Avg Similarity Score", f"{avg_score:.4f}")
        with col3:
            st.metric("Confidence Fallbacks", aggs.get("confidence_fallbacks_count", 0))
        with col4:
            st.metric("Pipeline Failures", aggs.get("error_count", 0))
            
        st.markdown("#### ⏱️ Latency breakdown per stage (ms)")
        latencies = aggs.get("avg_latencies_ms", {})
        if latencies:
            lat_df = pd.DataFrame({
                "Pipeline Stage": ["Ingest Text", "Semantic Chunking", "Embedding Model", "Indexing Database", "Query Retrieval", "LLM Generation"],
                "Latency (ms)": [
                    latencies.get("ingest", 0.0),
                    latencies.get("chunk", 0.0),
                    latencies.get("embed", 0.0),
                    latencies.get("index", 0.0),
                    latencies.get("retrieval", 0.0),
                    latencies.get("generation", 0.0)
                ]
            })
            st.bar_chart(lat_df.set_index("Pipeline Stage"))
        else:
            st.info("No latency logs recorded yet. Query the assistant to generate logs.")
            
        st.markdown("---")
        
        # AWS Mapping Table
        st.markdown("### 🗺️ AWS Cloud Production Architecture Mapping")
        st.markdown("""
        Below is the mapping showing how the local pipeline elements correspond to a production AWS enterprise architecture.
        """)
        
        mapping_data = {
            "Local Component": [
                "data/documents/ folder",
                "ingestion.py (DocumentParser)",
                "ingestion.py (SemanticChunker)",
                "database.py (EmbeddingService)",
                "database.py (FAISSVectorStore)",
                "orchestrator.py (IndexingOrchestrator)",
                "logger.py (log_metric)",
                "api.py (FastAPI)",
                "app.py (Streamlit UI)"
            ],
            "AWS Production Component": [
                "Amazon S3 (Raw Documents Ingestion Bucket)",
                "AWS Lambda / Glue (Text extraction script)",
                "AWS Lambda / Glue (Tokenization & metadata tagging)",
                "Amazon SageMaker endpoint (HuggingFace/all-MiniLM model) or AWS Bedrock Cohere Embed",
                "Amazon OpenSearch Service (with k-NN index & Metadata filters)",
                "AWS Step Functions (Orchestrates S3 Event ➔ Extractor ➔ Chunker ➔ Embedder ➔ Indexer)",
                "Amazon CloudWatch (Custom Metrics and logs stream)",
                "Amazon ECS / Fargate (Containerized FastAPI service behind Application Load Balancer)",
                "AWS Amplify / S3 Static Web Hosting (Next.js/React or Streamlit on Fargate)"
            ],
            "Scalability Benefit": [
                "Durability, event triggers, life-cycle policies.",
                "Serverless scalability, parallel text processing.",
                "Custom python packages run in lambda layers or ECS tasks.",
                "Auto-scaling endpoints supporting high-throughput query loads.",
                "Distributed shards, millisecond latency for millions of documents, IAM security.",
                "Visual workflow, automatic retry policies, state machine tracking.",
                "Real-time dashboards, SLA violation alerts, Slack notifications.",
                "Container security, health check probes, target group routing.",
                "Global CDN caching, secure login via Amazon Cognito."
            ]
        }
        st.table(pd.DataFrame(mapping_data))
    else:
        st.info("Start query search or upload a document to initialize telemetry.")
