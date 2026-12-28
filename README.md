# Aegis RAG: Enterprise Knowledge Assistant & AWS Architecture Reference

Aegis RAG is a portfolio-grade, production-structured Retrieval-Augmented Generation (RAG) system. It simulates an internal corporate knowledge assistant capable of parsing, chunking, embedding, indexing, and querying multi-format enterprise documents (`.pdf`, `.txt`, `.docx`) using natural language.

The project runs **entirely locally for free** using open-source embedding models and simulated mock generation, but its code structure and API boundaries are designed to map directly to an enterprise-grade AWS serverless infrastructure.

---

## 🏗️ Architecture Design

### 1. Local Development Flow
```mermaid
graph TD
    A[Local Documents Folder / API Upload] -->|New / Changed Files| B(Indexing Orchestrator)
    B -->|Stage 1: Extractor| C[Document Parser: PyPDF/Docx]
    C -->|Stage 2: Chunking| D[Semantic Chunker: Sentence-Aware Overlap]
    D -->|Stage 3: Embedding| E[Embedding Service: sentence-transformers]
    E -->|Stage 4: Indexing| F[(FAISS Vector Database)]
    
    G[User Query via Streamlit or HTML5] -->|REST Request| H(FastAPI Server)
    H -->|Query Embedding| E
    E -->|Cosine Similarity Search| F
    F -->|Simulated Access Control Filter| I[Retrieved Chunks]
    I -->|Confidence Gate Threshold 0.40| J{Passed?}
    J -->|Yes| K[LLM Generation: Claude / OpenAI / Mock]
    J -->|No| L[Grounded Fallback Response]
    K --> M[Grounded Answer with Citations]
    L --> M
```

### 2. Production AWS Serverless Infrastructure
```mermaid
graph TD
    A[Enterprise Document Upload] -->|Write Object| B[(Amazon S3 Raw Bucket)]
    B -->|S3 Event Notification| C[AWS Lambda Ingestion Trigger]
    C -->|Trigger State Machine| D{AWS Step Functions Orchestrator}
    
    subgraph Step Functions Pipeline
        D -->|State 1: Extract| E[AWS Lambda Text Extractor]
        E -->|State 2: Chunk| F[AWS Lambda Semantic Chunker]
        F -->|State 3: Embed| G[Amazon SageMaker / Bedrock Endpoint]
        G -->|State 4: Index| H[Amazon OpenSearch Service with k-NN]
    end
    
    I[User Chat Client] -->|HTTPS Request| J[Amazon API Gateway]
    J -->|API Request| K[Amazon ECS Fargate Cluster]
    K -->|Query Embeddings| G
    G -->|k-NN Cosine Query + Metadata Filter| H
    H -->|Filtered Grounding Context| K
    K -->|Grounded LLM Prompt| L[Amazon Bedrock Claude v3]
    L -->|Streaming Grounded Response| I
```

---

## 🗺️ Local to AWS Production Mapping

This project is built to mirror AWS deployment practices. The table below outlines how each local file/concept matches its cloud-based equivalent:

| Local Component | AWS Production Service | Role in Enterprise Pipeline |
| :--- | :--- | :--- |
| **`data/documents/`** | **Amazon S3** | Durable object storage for raw document ingestion (with lifecycle transition rules to Glacier). |
| **`ingestion.py`** | **AWS Lambda** / **AWS Glue** | Extract raw text and metadata (page numbers, headers) using serverless compute. |
| **`orchestrator.py`** | **AWS Step Functions** | Composable workflow orchestrating ingestion stages with custom retry and error handling. |
| **`database.py`** (`EmbeddingService`) | **Amazon SageMaker** / **AWS Bedrock** | Serverless embedding models running `all-MiniLM-L6` or `cohere.embed-v3` as a high-throughput endpoint. |
| **`database.py`** (`FAISSVectorStore`) | **Amazon OpenSearch Service** | Distributed OpenSearch clusters running k-NN vector search indexes with metadata filter criteria. |
| **`retrieval.py`** | **Amazon ECS Fargate** | Compute layer performing query matching and executing metadata filters for security. |
| **`generation.py`** | **Amazon Bedrock (Claude)** | Prompt execution environment invoking LLMs with strict system parameters and token windows. |
| **`logger.py`** | **Amazon CloudWatch** | Structured logger capturing operational logs, query latency, and system error events. |
| **`api.py`** (`FastAPI`) | **Amazon ECS Fargate** / **API Gateway** | REST API endpoints exposed to the enterprise frontend via an Application Load Balancer (ALB). |
| **`app.py`** / **`frontend/`** | **AWS Amplify** / **S3 Web Hosting** | Secure, globally distributed content delivery network (CDN) hosting the user chat portal. |

---

## 🚀 Getting Started (Local Run)

### 1. Prerequisites
- **Python 3.8 to 3.10** installed.
- Internet connection (to download the 90MB embeddings model on the first run).

### 2. Setup Environment
```bash
# Clone the repository and navigate to the directory
cd /Users/mac/Downloads/rag

# Activate the virtual environment
source venv/bin/activate

# Install dependencies (already completed in workspace)
pip install -r requirements.txt
```

### 3. Initialize the Vector Store (Baseline Sync)
Before starting the servers, run the initialization script. This indexes the pre-written mock documents located in `data/documents/` (HR Policy, Security Playbook, and Financial Report) and maps them to their respective departments (`hr`, `engineering`, `finance`):
```bash
python initialize_index.py
```

### 4. Run the REST API Backend (FastAPI)
Launch the FastAPI development server:
```bash
python main.py
```
*The API is now running at `http://localhost:8000`. You can inspect the interactive Swagger API documentation at `http://localhost:8000/docs`.*

### 5. Launch the Chat Interface
You can run either (or both) of the following interfaces to demo the application:

#### Option A: Streamlit UI (Rich Dashboard & telemetry)
In a new terminal window:
```bash
./venv/bin/streamlit run app.py
```
*Access the dashboard at `http://localhost:8501`.*

#### Option B: Premium HTML/JS Web Portal (Sleek Glassmorphic Interface)
The FastAPI server serves the custom HTML/JS/CSS frontend directly at the root URL. 
Just open your browser and visit:
```
http://localhost:8000/
```

---

## 🧠 Engineering Challenges & Solutions

### 1. Semantic Chunking Strategy
* **Challenge:** Simple character-based splitting frequently cuts sentences in half, causing loss of contextual logic and degrading retrieval relevance.
* **Solution:** We implemented a **Sentence-Aware Semantic Chunker** (`ingestion.py`). It splits text into complete sentences first, then groups adjacent sentences until the estimated token length reaches the target boundary (500–800 tokens, or ~375-600 words). Additionally, we implement an overlap window of ~100 tokens. This ensures that narrative structure is retained across boundary transitions, leading to highly cohesive embedding vectors.

### 2. Retrieval & LLM Latency
* **Challenge:** Embedding generation and LLM API calls are expensive and slow, impacting real-time search experience.
* **Solution:** 
  1. We normalize our local embeddings and execute inner-product FAISS queries in C++ memory space, running search matching in under **1.5ms**.
  2. In `logger.py`, we write custom context managers (`RequestTimer`) to monitor and stream latencies to a local metrics log, mirroring CloudWatch metrics logging.
  3. In production, we deploy OpenSearch with k-NN sharding and enable CloudFront CDN caching for identical queries, and stream Bedrock responses to lower time-to-first-token (TTFT).

### 3. Data Freshness & Incremental Indexing
* **Challenge:** Re-embedding the entire knowledge base during updates wastes CPU time and api costs.
* **Solution:** We created an **Incremental Sync Engine** using an MD5 hash tracking file (`data/indexing_state.json`). When synchronizing, the engine computes file hashes and compares them to the recorded baseline. It isolates modified or new files, generates embeddings *only* for their chunks, deletes the outdated records from FAISS, and appends the new ones. Deleted source documents are immediately purged from the vector index.

### 4. Hallucination Risk & Grounding Gates
* **Challenge:** LLMs are prone to making up facts (hallucinating) when queries do not match document text.
* **Solution:** We established a multi-layered guardrail:
  1. **Confidence Threshold Gate:** If the cosine similarity score of the top retrieved chunks is below `0.40`, we completely bypass the LLM call and return a pre-configured grounded fallback response, avoiding hallucinations and saving API token costs.
  2. **System Prompt Constraint:** The system prompt explicitly enforces that answers must be derived *only* from the provided context blocks.
  3. **Citations:** The model is instructed to append file and page source brackets (e.g., `[hr_policy.txt, Page 1]`) to every factual claim, allowing the user to trace grounding.

### 5. Access Control (Metadata Filtering)
* **Challenge:** Document assistants must respect corporate security clearance (e.g., engineers shouldn't see HR compensation reviews).
* **Solution:** We simulate **Role-Based Access Control (RBAC)** via metadata filters. When documents are uploaded, they are tagged with a target `department` (e.g. `hr`, `engineering`). During a query search, the user's role/department profile is passed as a filter. The vector search engine excludes any document chunk whose tag does not match the user's department (except for documents tagged as `all`). In production, this is executed as a boolean filter clause within the OpenSearch k-NN query.
