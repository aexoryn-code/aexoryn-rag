# Aexoryn RAG

> **Production-ready Enterprise Knowledge Engine**  
> MIT License — Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG

A high-security, multi-layer Retrieval-Augmented Generation (RAG) system built on FastAPI, LangGraph, Qdrant, and OpenAI. Designed for enterprise use with prompt injection defense, PII redaction, hybrid vector search, BGE reranking, and full observability.

---

## System Architecture

### Full RAG Pipeline Flow

```mermaid
flowchart TD
    A([User Query]) --> B[Rate Limiter\nRedis Sliding Window]
    B --> C{JWT / API Key\nAuthentication}
    C -- Unauthorized --> E1([401 Unauthorized])
    C -- Authorized --> D[Guardrail Layer\nPrompt Injection Detection]

    D -- BLOCKED --> E2([Security Violation Response])
    D -- PASS --> F[PII Redactor\nPresidio / Regex]

    F --> G[Query Transformer]
    G -- HyDE --> G1[Generate Hypothetical Doc\ngpt-4o-mini]
    G -- Rewrite --> G2[Query Rewriter\ngpt-4o-mini]
    G -- Multi-Query --> G3[Generate N Variants\ngpt-4o-mini]

    G1 & G2 & G3 --> H[Hybrid Retriever\nQdrant]
    H --> H1[Dense Search\ntext-embedding-3-large\nCosine Similarity]
    H --> H2[Sparse Search\nBM25 / FastEmbed\nDot Product]
    H1 & H2 --> I[RRF Fusion\nReciprocal Rank Fusion]

    I --> J[BGE Reranker\nbge-reranker-v2-m3\nCross-Encoder]

    J --> K{Context\nSufficiency Check}
    K -- Insufficient --> E3([I cannot find this information\nin the official records.])
    K -- Sufficient --> L[Context Assembly\nToken-Limited Window]

    L --> M[Answer Generator\ngpt-4o]
    M --> N[Source Attribution\nCitation Builder]
    N --> O[Audit Log\nPostgreSQL]
    O --> P([Grounded Answer + Citations])

    style D fill:#ff6b6b,color:#fff
    style F fill:#ffa94d,color:#fff
    style J fill:#51cf66,color:#fff
    style K fill:#339af0,color:#fff
    style M fill:#845ef7,color:#fff
```

### Document Ingestion Flow

```mermaid
flowchart LR
    A([Upload File\nPDF/DOCX/TXT/MD/HTML/CSV]) --> B[File Validator\nType + Size Check]
    B --> C[Text Extractor\npypdf / python-docx\nBeautifulSoup]
    C --> D[Preprocessor\nNormalize Unicode\nStrip Control Chars]
    D --> E[Semantic Chunker\nSentence Similarity\nBGE MiniLM]
    E --> F[PII Scan\nPresidio on chunks]
    F --> G[Dense Embedder\ntext-embedding-3-large\nOpenAI API]
    F --> H[Sparse Embedder\nBM25 / FastEmbed]
    G & H --> I[(Qdrant\nVector Store)]
    E --> J[(PostgreSQL\nChunk Metadata)]
    J --> K([Indexed ✓])
    I --> K
```

### Security Layers

```mermaid
flowchart TD
    Q([Raw Query]) --> L1[Layer 1: Rate Limiter\nRedis Sliding Window\n60 req/min per IP]
    L1 --> L2[Layer 2: Authentication\nJWT Bearer + API Key\nRole-Based Access]
    L2 --> L3[Layer 3: Guardrails\nRegex Pattern Matching\n18 Injection Signatures]
    L3 --> L4[Layer 4: PII Redaction\nMicrosoft Presidio\n17 Entity Types]
    L4 --> L5[Layer 5: Context Sandbox\nAnswer ONLY from\nRetrieved Documents]
    L5 --> L6[Layer 6: Source Attribution\nEvery Claim Must Be\nCited with doc + page]
    L6 --> R([Safe, Grounded Response])

    style L3 fill:#e03131,color:#fff
    style L4 fill:#e8590c,color:#fff
    style L5 fill:#2f9e44,color:#fff
```

---

## Project Structure

```
aexoryn-rag/
├── aexoryn_rag/
│   ├── __init__.py
│   ├── config.py              # Pydantic Settings — all config via env vars
│   ├── main.py                # FastAPI app factory + lifespan
│   ├── security.py            # JWT, OAuth2, Guardrails, Rate Limiter
│   ├── pii_redactor.py        # Presidio + regex PII detection/masking
│   ├── observability.py       # structlog, OpenTelemetry, LangSmith
│   ├── embedder.py            # OpenAI / Cohere / local embedding service
│   ├── chunker.py             # Semantic, fixed, recursive chunking
│   ├── ingestor.py            # End-to-end document ingestion pipeline
│   ├── retriever.py           # Dense + sparse hybrid retrieval (RRF)
│   ├── reranker.py            # BGE cross-encoder reranker
│   ├── query_transformer.py   # HyDE, query rewriting, multi-query
│   ├── generator.py           # Context-aware LLM generation
│   ├── graph.py               # LangGraph stateful pipeline
│   ├── models/
│   │   ├── schemas.py         # Pydantic request/response models
│   │   └── database.py        # SQLAlchemy async ORM models
│   └── routers/
│       ├── auth.py            # Register, login, JWT, API keys
│       ├── ingest.py          # Document upload and management
│       ├── query.py           # RAG query + streaming endpoint
│       └── admin.py           # Health, stats, user management
├── tests/
│   ├── test_security.py       # Guardrails, JWT, rate limiter tests
│   ├── test_retriever.py      # RRF, hybrid search, reranker tests
│   └── test_ingestor.py       # Extraction, chunking, PII tests
├── docker/
│   ├── Dockerfile             # Multi-stage production image
│   ├── docker-compose.yml     # Full stack (app + postgres + qdrant + redis + nginx)
│   └── nginx.conf             # Reverse proxy + SSL + rate limiting
├── scripts/
│   ├── init_db.py             # Create tables + seed admin user
│   └── ingest_docs.py         # CLI for bulk document ingestion
├── .env.example               # Template for environment variables
├── requirements.txt
└── README.md
```

---

## Quick Start (Local Development)

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- OpenAI API key

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/aexoryn-code/aexoryn-rag.git
cd aexoryn-rag

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and fill in:
#   OPENAI_API_KEY=sk-...
#   SECRET_KEY=<generate with: python -c "import secrets; print(secrets.token_urlsafe(64))">
#   POSTGRES_URL=postgresql+asyncpg://aexoryn:password@localhost:5432/aexoryn_rag
```

### 3. Start Infrastructure

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:v1.10.0
docker run -d --name redis -p 6379:6379 redis:7-alpine
docker run -d --name postgres \
  -e POSTGRES_DB=aexoryn_rag \
  -e POSTGRES_USER=aexoryn \
  -e POSTGRES_PASSWORD=password \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 4. Initialize Database

```bash
python scripts/init_db.py init --seed-admin \
  --admin-email admin@aexoryn.local \
  --admin-password "Admin@12345!"
```

### 5. Run the Application

```bash
python -m aexoryn_rag.main
# or
uvicorn aexoryn_rag.main:app --reload --port 8000
```

API is now live at **http://localhost:8000**  
Swagger UI: **http://localhost:8000/docs**

---

## Docker Deployment (Production)

### 1. Configure Environment

```bash
cp .env.example .env
# Set all required values in .env, especially:
#   SECRET_KEY, OPENAI_API_KEY, POSTGRES_PASSWORD, REDIS_PASSWORD
```

### 2. Build and Start All Services

```bash
cd docker
docker compose up -d --build
```

This starts:
| Service | Port | Description |
|---|---|---|
| `aexoryn` | 8000 | FastAPI application |
| `postgres` | 5432 | PostgreSQL 16 + pgvector |
| `qdrant` | 6333 | Qdrant vector database |
| `redis` | 6379 | Redis cache + rate limiter |
| `nginx` | 80/443 | Reverse proxy |

### 3. Initialize Database (First Run Only)

```bash
docker compose exec aexoryn python scripts/init_db.py init --seed-admin
```

### 4. Monitor Logs

```bash
docker compose logs -f aexoryn
```

### 5. Enable Observability (Optional)

```bash
docker compose --profile observability up -d
# Arize Phoenix UI: http://localhost:6006
```

### 6. Health Check

```bash
curl http://localhost:8000/health
# → {"status": "ok", "service": "aexoryn-rag", "version": "1.0.0"}
```

---

## API Reference

### Authentication

```bash
# Register
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"user@example.com","username":"alice","password":"Secure@123"}'

# Login
curl -X POST http://localhost:8000/api/v1/auth/token \
  -F "username=alice" -F "password=Secure@123"
# → {"access_token":"eyJ...", "refresh_token":"eyJ...", "token_type":"bearer"}
```

### Ingest Documents

```bash
# Upload a PDF
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -H "Authorization: Bearer <token>" \
  -F "file=@report.pdf" \
  -F "collection=legal" \
  -F "language=en"
# → {"job_id":"...", "status":"pending"}

# Check job status
curl http://localhost:8000/api/v1/ingest/jobs/<job_id> \
  -H "Authorization: Bearer <token>"
```

### Query

```bash
# Standard query
curl -X POST http://localhost:8000/api/v1/query/ \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the annual leave policy?",
    "collection": "hr",
    "transform_strategy": "hyde",
    "include_sources": true
  }'

# Streaming query (SSE)
curl -X POST http://localhost:8000/api/v1/query/stream \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -N -d '{"query": "Summarize Q3 results", "collection": "finance"}'
```

### Bulk Ingestion via CLI

```bash
# Ingest all PDFs in a folder
python scripts/ingest_docs.py ./documents/ \
  --collection legal \
  --owner-id <user-uuid> \
  --concurrency 5
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI API key (required) |
| `SECRET_KEY` | random | JWT signing key — **must change in production** |
| `POSTGRES_URL` | local | PostgreSQL connection URL |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4o` | Answer generation model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder model |
| `CHUNK_STRATEGY` | `semantic` | `semantic`, `fixed`, `recursive` |
| `HYBRID_ALPHA` | `0.7` | Dense/sparse weight (1.0=dense only) |
| `TOP_K_RETRIEVAL` | `20` | Candidates before reranking |
| `TOP_K_RERANK` | `5` | Final chunks after reranking |
| `HYDE_ENABLED` | `true` | Enable HyDE query transformation |
| `GUARDRAILS_ENABLED` | `true` | Enable prompt injection detection |
| `PII_REDACTION_ENABLED` | `true` | Enable PII masking before LLM calls |
| `RATE_LIMIT_PER_MINUTE` | `60` | API requests per minute per IP |

---

## Running Tests

```bash
pytest tests/ -v --cov=aexoryn_rag --cov-report=term-missing

# Run specific test file
pytest tests/test_security.py -v
pytest tests/test_retriever.py -v
pytest tests/test_ingestor.py -v
```

---

## Security Model

| Threat | Defense |
|---|---|
| Prompt Injection | 18-pattern regex guardrail (HIGH/MEDIUM severity) |
| Jailbreak | Role impersonation + DAN keyword detection |
| System Prompt Extraction | Extraction pattern blocking |
| PII Leakage | Presidio + regex redaction before LLM API calls |
| Hallucination | Context sandboxing — answer only from retrieved docs |
| DDoS | Redis sliding-window rate limiter (per IP + per user) |
| Credential Theft | bcrypt password hashing, JWT rotation, API key hashing |
| Token Flooding | Query length limit (4096 chars) |
| File Upload Attacks | Extension allowlist + size limit (50 MB default) |
| Unauthorized Access | OAuth2 JWT + API key dual authentication |

---

## License

```
MIT License
Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
```
