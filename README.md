# Vector Search PoC: PostgreSQL 19 + pgvector 1.0 on WSL (Rootless Podman)

Hands-on lab for **semantic search, RAG, recommendations and GenAI** using PostgreSQL as the vector store.

## Table of Contents

- [1. Overview and Compatibility](#1-overview-and-compatibility)
   - [1.1 What you will build](#11-what-you-will-build)
   - [1.2 Verified version matrix (22 December 2026)](#12-verified-version-matrix-22-december-2026)
   - [1.3 What was tested and what was not](#13-what-was-tested-and-what-was-not)
   - [1.4 Version-specific limitations](#14-version-specific-limitations)
- [2. Environment Preparation](#2-environment-preparation)
   - [2.1 WSL settings](#21-wsl-settings)
   - [2.2 Install packages](#22-install-packages)
   - [2.3 Check rootless Podman](#23-check-rootless-podman)
   - [2.4 Project folder and settings](#24-project-folder-and-settings)
- [3. Deploy PostgreSQL 19 with pgvector](#3-deploy-postgresql-19-with-pgvector)
   - [3.1 Pull the image](#31-pull-the-image)
   - [3.2 Run the container](#32-run-the-container)
   - [3.3 Validate](#33-validate)
- [4. Vector Embeddings and Similarity Basics](#4-vector-embeddings-and-similarity-basics)
   - [4.1 Core ideas](#41-core-ideas)
   - [4.2 Try it with 3 dimensions](#42-try-it-with-3-dimensions)
- [5. Generate and Store Embeddings](#5-generate-and-store-embeddings)
   - [5.1 Python environment](#51-python-environment)
   - [5.2 Create the schema](#52-create-the-schema)
   - [5.3 Shared Python helper](#53-shared-python-helper)
   - [5.4 Load sample data](#54-load-sample-data)
   - [5.5 Verify, update and delete](#55-verify-update-and-delete)
- [6. Semantic Search and Hybrid Search](#6-semantic-search-and-hybrid-search)
- [7. Recommendation System](#7-recommendation-system)
- [8. RAG and GenAI Integration](#8-rag-and-genai-integration)
   - [8.1 RAG retrieval](#81-rag-retrieval)
   - [8.2 Semantic cache for LLM calls](#82-semantic-cache-for-llm-calls)
   - [8.3 Optional: answer with a local LLM](#83-optional-answer-with-a-local-llm)
- [9. Exact vs Approximate Search](#9-exact-vs-approximate-search)
- [10. Indexing, Tuning and Benchmarking](#10-indexing-tuning-and-benchmarking)
   - [10.1 HNSW and IVFFlat](#101-hnsw-and-ivfflat)
   - [10.2 Load the benchmark data](#102-load-the-benchmark-data)
   - [10.3 Query plans and index validation](#103-query-plans-and-index-validation)
   - [10.4 Create and tune indexes](#104-create-and-tune-indexes)
   - [10.5 Benchmark: latency, recall, build time, size](#105-benchmark-latency-recall-build-time-size)
   - [10.6 Filtered search and distance thresholds](#106-filtered-search-and-distance-thresholds)
   - [10.7 Smaller indexes: halfvec and binary quantization](#107-smaller-indexes-halfvec-and-binary-quantization)
- [11. Best Practices, Limitations and Tricks](#11-best-practices-limitations-and-tricks)
   - [11.1 Advantages](#111-advantages)
   - [11.2 Limitations](#112-limitations)
   - [11.3 Best practices and tricks](#113-best-practices-and-tricks)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Cheat Sheet](#13-cheat-sheet)
- [14. Final Validation](#14-final-validation)
- [15. Cleanup](#15-cleanup)
- [16. References](#16-references)

## 1. Overview and Compatibility

### 1.1 What you will build

```mermaid
flowchart LR
    A[Text: docs and products] --> B[Embedding model<br/>all-MiniLM-L6-v2]
    B --> C[(PostgreSQL 19<br/>pgvector 1.0.0)]
    Q[User question] --> B
    C --> D[Semantic search]
    C --> E[Recommendations]
    C --> F[RAG prompt] --> G[LLM]
```

### 1.2 Verified version matrix (22 December 2026)

| Component | Version | Note |
|---|---|---|
| PostgreSQL | 19.0 (GA 19 November 2026) | First release of a new major; 19.1 is expected in Q1 2027 |
| pgvector | 1.0.0 (8 December 2026) | Supports PostgreSQL 15 to 19 |
| Image | `docker.io/pgvector/pgvector:1.0.0-pg19-trixie` | Official, pinned tag (Debian trixie) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | 384 dimensions, CPU only, via `fastembed` |
| Host | Ubuntu 24.04 on WSL2 | Python 3.12 |

### 1.3 What was tested and what was not

| Part | Status |
|---|---|
| All SQL and Python files, plans, benchmarks | ✅ **Confirmed** on PostgreSQL 19.0 + pgvector 1.0.0 **built from source**, Ubuntu 24.04, 1 vCPU, 3 GB RAM |
| Embeddings in the confirmed output | ✅ Same model, from a local fp32 ONNX copy; your scores may differ slightly |
| Podman, WSL and container image steps (sections 2 and 3) | ⚠️ **Not executed** by the author of this guide; expected outputs are predicted |
| Optional local LLM with Ollama (section 8.3) | ⚠️ **Not executed** |

### 1.4 Version-specific limitations

- **PostgreSQL 19.0** is a `.0` release: good for a PoC, wait for a minor release and your own testing before production.
- **pgvector 1.0.0** does not support PostgreSQL 13 or 14.
- **Changed defaults in 1.0.0** (older blogs will mislead you):
  - `hnsw.iterative_scan` is now `strict_order` (was `off`).
  - `ivfflat.probes` is now `-1`, meaning `sqrt(lists)` (was `1`).
  - `ivfflat.iterative_scan` is still `off`.
- **Index dimension limits:** `vector` 2,000, `halfvec` 4,000, `bit` 64,000. A `vector` column can store up to 16,000.
- **PostgreSQL 18+ images** keep data under `/var/lib/postgresql`, not `/var/lib/postgresql/data`.

[⬆ Back to Top](#table-of-contents)

---

## 2. Environment Preparation

### 2.1 WSL settings

Run in **Windows PowerShell**:

```powershell
wsl --update          # latest WSL kernel
wsl -l -v             # VERSION column must show 2
```

Run in **Ubuntu** to enable systemd (needed by rootless Podman):

```bash
grep -q "systemd=true" /etc/wsl.conf 2>/dev/null || printf '[boot]\nsystemd=true\n' | sudo tee -a /etc/wsl.conf
```

- If `/etc/wsl.conf` already has a `[boot]` section, add `systemd=true` under it by hand.
- Then run `wsl --shutdown` in PowerShell and reopen Ubuntu.
- Recommended resources: 4 CPUs, 8 GB RAM, 10 GB free disk (`%UserProfile%\.wslconfig`, `[wsl2]` section, `memory=8GB`, `processors=4`).

### 2.2 Install packages

```bash
sudo apt update
sudo apt install -y podman uidmap slirp4netns python3-venv python3-pip
```

- `uidmap`: user ID mapping for rootless containers.
- `slirp4netns`: rootless networking.

### 2.3 Check rootless Podman

```bash
podman --version
podman info --format '{{.Host.Security.Rootless}}'
grep "$USER" /etc/subuid /etc/subgid
```

Expected (numbers vary):

```text
podman version 4.9.x
true
/etc/subuid:youruser:100000:65536
/etc/subgid:youruser:100000:65536
```

If the `grep` prints nothing:

```bash
sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 "$USER" && podman system migrate
```

### 2.4 Project folder and settings

```bash
mkdir -p ~/pgvector-poc/{sql,scripts} && cd ~/pgvector-poc
cat > env.sh <<'EOF'
export PGHOST=127.0.0.1 PGPORT=5439 PGUSER=postgres PGPASSWORD=postgres PGDATABASE=vectordb
# run SQL inside the container and stop at the first error
psqlv() { podman exec -i pgv19 psql -U postgres -d vectordb -v ON_ERROR_STOP=1 "$@"; }
EOF
source env.sh
```

- Run every later command from `~/pgvector-poc`.
- In a new terminal: `cd ~/pgvector-poc && source env.sh`.
- The password is for a local lab only.

[⬆ Back to Top](#table-of-contents)

---

## 3. Deploy PostgreSQL 19 with pgvector

### 3.1 Pull the image

```bash
podman pull docker.io/pgvector/pgvector:1.0.0-pg19-trixie
```

### 3.2 Run the container

```bash
podman volume create pgv19data

podman run -d --name pgv19 \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=vectordb \
  -p 127.0.0.1:5439:5432 \
  -v pgv19data:/var/lib/postgresql \
  --shm-size=1g \
  docker.io/pgvector/pgvector:1.0.0-pg19-trixie \
  -c shared_buffers=512MB \
  -c maintenance_work_mem=512MB
```

| Parameter | Purpose |
|---|---|
| `-p 127.0.0.1:5439:5432` | Reachable only from this machine, on port 5439 |
| `-v pgv19data:/var/lib/postgresql` | Persistent named volume (PG18+ path) |
| `--shm-size=1g` | Parallel HNSW builds use shared memory; keep it at least as large as `maintenance_work_mem` |
| `-c shared_buffers` | Cache for table and index pages |
| `-c maintenance_work_mem` | Memory for index builds |

### 3.3 Validate

```bash
sleep 10
podman exec pgv19 pg_isready -U postgres
psqlv -c "CREATE EXTENSION IF NOT EXISTS vector;"
psqlv -c "SELECT version();" -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
psqlv -c "LOAD 'vector';" -c "SELECT name, setting FROM pg_settings WHERE name ~ '^(hnsw|ivfflat)\.(ef_search|probes|iterative_scan)$' ORDER BY 1;"
```

Expected:

```text
/var/run/postgresql:5432 - accepting connections
 PostgreSQL 19.0 ...
 1.0.0
 hnsw.ef_search         | 40
 hnsw.iterative_scan    | strict_order
 ivfflat.iterative_scan | off
 ivfflat.probes         | -1
```

[⬆ Back to Top](#table-of-contents)

---

## 4. Vector Embeddings and Similarity Basics

### 4.1 Core ideas

- **Embedding:** a list of numbers that represents meaning. Similar meaning gives nearby vectors.
- **Dimension:** how many numbers. It is fixed by the model (384 here).
- **Similarity search:** "give me the rows whose vectors are closest to this one".
- **Rule:** stored vectors and query vectors must come from the **same model**.

| Metric | Operator | Index operator class | Meaning | Use when |
|---|---|---|---|---|
| Cosine distance | `<=>` | `vector_cosine_ops` | Angle between vectors; similarity = `1 - distance` | Text embeddings (default choice) |
| Euclidean (L2) | `<->` | `vector_l2_ops` | Straight-line distance | Magnitude matters (images, sensor features) |
| Inner product | `<#>` | `vector_ip_ops` | Returns the **negative** inner product | Normalised vectors, fastest to compute |

- All operators return "smaller is closer", so always `ORDER BY ... ASC`.
- For vectors of length 1, all three metrics give the same ranking.

### 4.2 Try it with 3 dimensions

```bash
cat > sql/01_vectors_101.sql <<'EOF'
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS toy;
CREATE TABLE toy (name text PRIMARY KEY, embedding vector(3));
-- dimensions (hand-made): [animal, vehicle, size]
INSERT INTO toy VALUES
 ('cat',   '[0.9,0.0,0.2]'),
 ('dog',   '[0.9,0.0,0.3]'),
 ('tiger', '[0.9,0.0,0.8]'),
 ('car',   '[0.0,0.9,0.4]'),
 ('truck', '[0.0,0.9,0.9]');

SELECT name,
       round((embedding <-> q)::numeric, 4)        AS l2_distance,
       round((embedding <=> q)::numeric, 4)        AS cosine_distance,
       round((1 - (embedding <=> q))::numeric, 4)  AS cosine_similarity,
       round(((embedding <#> q) * -1)::numeric, 4) AS inner_product
FROM toy, (SELECT embedding AS q FROM toy WHERE name = 'cat') AS t
WHERE name <> 'cat'
ORDER BY embedding <=> q;

-- Same query vector, different metric, different winner
SELECT 'l2' AS metric, string_agg(name, ', ' ORDER BY embedding <-> '[0.9,0,0.2]') AS ranking FROM toy
UNION ALL
SELECT 'cosine', string_agg(name, ', ' ORDER BY embedding <=> '[0.9,0,0.2]') FROM toy
UNION ALL
SELECT 'inner_product', string_agg(name, ', ' ORDER BY embedding <#> '[0.9,0,0.2]') FROM toy;

-- Normalised vectors: cosine and inner product agree
SELECT name, round(vector_norm(l2_normalize(embedding))::numeric, 3) AS norm_after,
       vector_dims(embedding) AS dims
FROM toy ORDER BY name;
EOF
```

```bash
psqlv < sql/01_vectors_101.sql
```

Confirmed output (main parts):

```text
 name  | l2_distance | cosine_distance | cosine_similarity | inner_product
 dog   |      0.1000 |          0.0053 |            0.9947 |        0.8700
 tiger |      0.6000 |          0.1263 |            0.8737 |        0.9700
 truck |      1.4526 |          0.8466 |            0.1534 |        0.1800
 car   |      1.2884 |          0.9119 |            0.0881 |        0.0800

 l2            | cat, dog, tiger, car, truck
 cosine        | cat, dog, tiger, truck, car
 inner_product | tiger, dog, cat, truck, car
```

- Inner product ranks `tiger` first because it is a longer vector. Normalise if length should not count.

[⬆ Back to Top](#table-of-contents)

---

## 5. Generate and Store Embeddings

### 5.1 Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "psycopg[binary]==3.3.10" "pgvector==0.5.1" "fastembed==0.10.0" numpy
```

- The model (about 90 MB) downloads on first use, so internet access is needed once.
- In a new terminal run `source .venv/bin/activate` again.

### 5.2 Create the schema

```bash
cat > sql/02_schema.sql <<'EOF'
DROP TABLE IF EXISTS purchases, customers, products, documents, llm_cache;

CREATE TABLE documents (
    id        int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    category  text NOT NULL,
    title     text NOT NULL,
    content   text NOT NULL,
    model     text NOT NULL,
    embedding vector(384) NOT NULL,
    fts       tsvector GENERATED ALWAYS AS
              (to_tsvector('english', title || ' ' || content)) STORED
);
CREATE INDEX ON documents USING gin (fts);
CREATE INDEX ON documents (category);

CREATE TABLE products (
    id          int PRIMARY KEY,
    name        text NOT NULL,
    category    text NOT NULL,
    price       numeric(10,2) NOT NULL,
    in_stock    boolean NOT NULL DEFAULT true,
    description text NOT NULL,
    embedding   vector(384) NOT NULL
);

CREATE TABLE customers (id int PRIMARY KEY, name text NOT NULL);

CREATE TABLE purchases (
    customer_id int REFERENCES customers,
    product_id  int REFERENCES products,
    PRIMARY KEY (customer_id, product_id)
);

CREATE TABLE llm_cache (
    id        int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question  text NOT NULL,
    answer    text NOT NULL,
    embedding vector(384) NOT NULL,
    created   timestamptz NOT NULL DEFAULT now()
);
EOF
```

```bash
psqlv < sql/02_schema.sql
```

- `vector(384)` rejects vectors of any other size.
- `model` records which model made each vector, which you need when you upgrade models.
- `fts` is a generated column for keyword and hybrid search.
- There is **no vector index yet**: with a few rows, exact search is faster and fully accurate.

### 5.3 Shared Python helper

```bash
cat > scripts/common.py <<'EOF'
import os
import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384 dimensions, CPU only
_model = None

def connect():
    conn = psycopg.connect(
        host=os.getenv("PGHOST", "127.0.0.1"), port=os.getenv("PGPORT", "5439"),
        user=os.getenv("PGUSER", "postgres"), password=os.getenv("PGPASSWORD", "postgres"),
        dbname=os.getenv("PGDATABASE", "vectordb"), autocommit=True)
    register_vector(conn)          # lets numpy arrays map to the vector type
    return conn

def embed(texts):
    """Turn a list of strings into a list of numpy vectors."""
    global _model
    if _model is None:
        path = os.getenv("MODEL_PATH")   # optional: offline copy of the model
        _model = TextEmbedding(MODEL, specific_model_path=path) if path else TextEmbedding(MODEL)
    return list(_model.embed(texts))
EOF
```

### 5.4 Load sample data

```bash
cat > scripts/load_data.py <<'EOF'
from common import MODEL, connect, embed

DOCS = [
 ("dba", "Backup policy", "Full database backups run every Sunday at 01:00. Incremental backups run daily and are retained for 30 days."),
 ("dba", "Point-in-time recovery", "To recover the database to an earlier moment, restore the last base backup and replay archived WAL files up to the target time."),
 ("dba", "Slow query handling", "When a query is slow, capture its plan with EXPLAIN ANALYZE, check for missing indexes and refresh planner statistics with ANALYZE."),
 ("dba", "Table bloat", "Dead tuples left by updates and deletes waste space. Autovacuum reclaims them; tune its thresholds for heavily updated tables."),
 ("dba", "Connection exhaustion", "The error too many clients already means max_connections is reached. Put a connection pooler such as PgBouncer in front of the database."),
 ("dba", "Replication lag", "If a standby falls behind the primary, check network throughput, long running queries on the standby and WAL generation rate."),
 ("dba", "Disk full", "When the data volume is full, do not delete files in pg_wal by hand. Extend the volume and check for inactive replication slots."),
 ("it",  "Password reset", "Employees who forget their login password can reset it from the self-service portal using multi-factor authentication."),
 ("it",  "VPN access", "Remote staff connect to the corporate network through the VPN client. Raise a ticket to request access."),
 ("it",  "Laptop replacement", "Company laptops are refreshed every four years. A damaged device can be replaced earlier with manager approval."),
 ("it",  "Phishing emails", "Do not click links in suspicious messages. Forward them to the security team using the report button."),
 ("it",  "Software installation", "Only approved applications may be installed. Request licensed software through the service catalogue."),
 ("hr",  "Annual leave", "Each employee gets 24 days of paid vacation per year. Up to 10 unused days can be carried forward."),
 ("hr",  "Sick leave", "If you are ill, inform your manager before the shift starts. A medical certificate is needed after three days."),
 ("hr",  "Work from home", "Staff may work remotely two days a week after agreeing the schedule with their team lead."),
 ("hr",  "Expense claims", "Submit travel and meal receipts within 30 days. Reimbursement is paid with the next salary cycle."),
 ("hr",  "Parental leave", "New parents are entitled to paid time off after the birth or adoption of a child."),
 ("hr",  "Training budget", "Every employee has a yearly learning allowance for courses, books and certification exams."),
]

PRODUCTS = [
 (1,"Trail Running Shoes","sports",89,True,"Lightweight shoes with deep grip for running on muddy mountain trails"),
 (2,"Road Running Shoes","sports",99,True,"Cushioned shoes for long distance running on pavement and marathon training"),
 (3,"Hydration Vest","sports",55,True,"Vest holding water bottles for long runs and hikes"),
 (4,"GPS Sports Watch","sports",199,True,"Watch tracking pace, distance, heart rate and routes for athletes"),
 (5,"Yoga Mat","sports",25,True,"Non slip mat for yoga, stretching and floor exercise"),
 (6,"Adjustable Dumbbells","sports",149,True,"Space saving weights for strength training at home"),
 (7,"Two Person Tent","outdoor",129,True,"Waterproof lightweight tent for camping and backpacking"),
 (8,"Sleeping Bag","outdoor",79,True,"Warm sleeping bag for cold nights while camping"),
 (9,"Camping Stove","outdoor",45,False,"Compact gas burner for cooking meals outdoors"),
 (10,"Hiking Backpack","outdoor",110,True,"40 litre pack with hip support for multi day treks"),
 (11,"Headlamp","outdoor",30,True,"Rechargeable head torch for hiking and camping after dark"),
 (12,"Mechanical Keyboard","electronics",85,True,"Keyboard with tactile switches for programmers and typists"),
 (13,"Wireless Mouse","electronics",35,True,"Ergonomic cordless mouse for office work"),
 (14,"4K Monitor","electronics",320,True,"27 inch high resolution display for coding and photo editing"),
 (15,"Noise Cancelling Headphones","electronics",249,True,"Over ear headphones that block noise for focus and travel"),
 (16,"Laptop Stand","electronics",40,True,"Aluminium stand raising a laptop screen to eye level"),
 (17,"Webcam","electronics",60,False,"Full HD camera with microphone for video meetings"),
 (18,"Espresso Machine","kitchen",210,True,"Pump machine brewing espresso and frothing milk for cappuccino"),
 (19,"Coffee Grinder","kitchen",65,True,"Burr grinder for fresh ground coffee beans"),
 (20,"Pour Over Kettle","kitchen",48,True,"Gooseneck kettle for precise filter coffee brewing"),
 (21,"Chef Knife","kitchen",70,True,"Sharp stainless steel knife for chopping vegetables and meat"),
 (22,"Air Fryer","kitchen",120,True,"Countertop cooker making crispy food with little oil"),
 (23,"PostgreSQL Internals Book","books",50,True,"Book explaining database storage, indexing and query planning"),
 (24,"Marathon Training Guide","books",22,True,"Book with weekly running plans and race nutrition advice"),
]

CUSTOMERS = {1: ("Asha", [2, 4]), 2: ("Bala", [18, 19]), 3: ("Chitra", [7, 8])}

with connect() as conn, conn.cursor() as cur:
    cur.execute("TRUNCATE documents, purchases, customers, products RESTART IDENTITY")
    vecs = embed([f"{t}. {c}" for _, t, c in DOCS])
    cur.executemany(
        "INSERT INTO documents (category, title, content, model, embedding) VALUES (%s,%s,%s,%s,%s)",
        [(*d, MODEL, v) for d, v in zip(DOCS, vecs)])
    vecs = embed([f"{p[1]}. {p[5]}" for p in PRODUCTS])
    cur.executemany("INSERT INTO products VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    [(*p, v) for p, v in zip(PRODUCTS, vecs)])
    for cid, (name, bought) in CUSTOMERS.items():
        cur.execute("INSERT INTO customers VALUES (%s,%s)", (cid, name))
        for pid in bought:
            cur.execute("INSERT INTO purchases VALUES (%s,%s)", (cid, pid))
    print(f"documents={len(DOCS)} products={len(PRODUCTS)} customers={len(CUSTOMERS)}")
EOF
```

```bash
python scripts/load_data.py
```

Expected:

```text
documents=18 products=24 customers=3
```

### 5.5 Verify, update and delete

```bash
cat > sql/03_verify.sql <<'EOF'
SELECT category, count(*), min(vector_dims(embedding)) AS dims,
       round(avg(vector_norm(embedding))::numeric, 3) AS avg_norm
FROM documents GROUP BY category ORDER BY category;

SELECT id, title, left(embedding::text, 45) || '...' AS embedding_preview,
       pg_column_size(embedding) AS bytes
FROM documents ORDER BY id LIMIT 3;

-- Update, upsert and delete work like any other column
BEGIN;
UPDATE products SET embedding = (SELECT embedding FROM products WHERE id = 2) WHERE id = 1;
INSERT INTO products
SELECT 1, name, category, 95, in_stock, description, embedding FROM products WHERE id = 1
ON CONFLICT (id) DO UPDATE SET price = EXCLUDED.price;
DELETE FROM products WHERE id = 24;
SELECT count(*) AS inside_txn FROM products;
ROLLBACK;
SELECT count(*) AS after_rollback FROM products;
EOF
```

```bash
psqlv < sql/03_verify.sql
```

Expected: `dims` 384, `avg_norm` 1.000, 1544 bytes per vector (`4 × 384 + 8`), 23 rows inside the transaction and 24 after rollback.

- When the source text changes, **re-embed it** in the same job. PostgreSQL will not do that for you.

[⬆ Back to Top](#table-of-contents)

---

## 6. Semantic Search and Hybrid Search

```bash
cat > scripts/search.py <<'EOF'
import sys
from common import connect, embed

query = sys.argv[1] if len(sys.argv) > 1 else "I cannot remember my login"
category = sys.argv[2] if len(sys.argv) > 2 else None
qv = embed([query])[0]

def show(label, sql, params):
    print(f"\n--- {label} ---")
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        print("(no match)")
    for title, score in rows:
        print(f"{score:8.4f}  {title}")

with connect() as conn:
    print(f"Query: {query!r}  category={category}")
    show("Keyword search (full text)",
         """SELECT title, ts_rank(fts, q)::float8
            FROM documents, plainto_tsquery('english', %s) q
            WHERE fts @@ q ORDER BY 2 DESC LIMIT 3""", (query,))
    show("Semantic search (cosine similarity)",
         """SELECT title, 1 - (embedding <=> %(v)s) FROM documents
            WHERE %(c)s::text IS NULL OR category = %(c)s
            ORDER BY embedding <=> %(v)s LIMIT 3""", {"v": qv, "c": category})
    show("Hybrid search (Reciprocal Rank Fusion)",
         """WITH sem AS (
                SELECT id, row_number() OVER (ORDER BY embedding <=> %(v)s) AS r
                FROM documents ORDER BY embedding <=> %(v)s LIMIT 10),
            kw AS (
                SELECT id, row_number() OVER (ORDER BY ts_rank(fts, q) DESC) AS r
                FROM documents, websearch_to_tsquery('english', %(or_q)s) q
                WHERE fts @@ q ORDER BY r LIMIT 10)
            SELECT d.title,
                   (coalesce(1.0/(60+sem.r),0) + coalesce(1.0/(60+kw.r),0))::float8 AS score
            FROM sem FULL JOIN kw USING (id) JOIN documents d USING (id)
            ORDER BY score DESC LIMIT 3""",
         {"v": qv, "or_q": " or ".join(query.split())})
EOF
```

```bash
python scripts/search.py "I cannot remember my login"
python scripts/search.py "database recovery using WAL" dba
python scripts/search.py "max_connections reached"
```

Confirmed (top result of each):

| Query | Keyword search | Semantic search |
|---|---|---|
| I cannot remember my login | no match | Password reset (0.50) |
| database recovery using WAL (`dba`) | no match | Point-in-time recovery (0.82) |
| max_connections reached | Connection exhaustion | Connection exhaustion (0.64) |

- **Semantic** search finds meaning even with no shared words.
- **Keyword** search is better for exact identifiers such as parameter names and error codes.
- **Hybrid** (Reciprocal Rank Fusion) merges both rank lists, so no score scaling is needed.
- Hybrid is **not automatically better**: try `"can I take time off when I have fever"`. Semantic puts *Sick leave* first, hybrid does not, because common words match other documents. Measure with your own queries.

[⬆ Back to Top](#table-of-contents)

---

## 7. Recommendation System

```bash
cat > sql/04_recommend.sql <<'EOF'
\echo '1) Similar items: "customers viewing Trail Running Shoes"'
SELECT p.name, p.category, p.price,
       round((1 - (p.embedding <=> s.embedding))::numeric, 3) AS similarity
FROM products p, (SELECT embedding FROM products WHERE id = 1) s
WHERE p.id <> 1 AND p.in_stock
ORDER BY p.embedding <=> (SELECT embedding FROM products WHERE id = 1)
LIMIT 4;

\echo '2) Personalised: average of each customer''s purchases, excluding owned items'
WITH taste AS (
    SELECT pu.customer_id, avg(p.embedding) AS profile
    FROM purchases pu JOIN products p ON p.id = pu.product_id
    GROUP BY pu.customer_id)
SELECT c.name AS customer, r.name AS recommended, r.similarity
FROM taste t
JOIN customers c ON c.id = t.customer_id
CROSS JOIN LATERAL (
    SELECT p.name, round((1 - (p.embedding <=> t.profile))::numeric, 3) AS similarity
    FROM products p
    WHERE p.in_stock
      AND NOT EXISTS (SELECT 1 FROM purchases x
                      WHERE x.customer_id = t.customer_id AND x.product_id = p.id)
    ORDER BY p.embedding <=> t.profile
    LIMIT 3) r
ORDER BY c.id, r.similarity DESC;

\echo '3) Business rules + similarity: cheaper alternatives to the GPS Sports Watch'
SELECT name, price,
       round((1 - (embedding <=> (SELECT embedding FROM products WHERE id = 4)))::numeric, 3) AS similarity
FROM products
WHERE price < 100 AND in_stock AND id <> 4
ORDER BY embedding <=> (SELECT embedding FROM products WHERE id = 4)
LIMIT 3;
EOF
```

```bash
psqlv < sql/04_recommend.sql
```

Confirmed (extract):

```text
Similar to Trail Running Shoes: Road Running Shoes 0.694, Hydration Vest 0.438
 Asha   | Trail Running Shoes | 0.573
 Bala   | Pour Over Kettle    | 0.428
 Chitra | Hiking Backpack     | 0.471
```

| Pattern | Query idea | Typical use |
|---|---|---|
| Item to item | Nearest to one product | "Similar products" |
| User profile | `avg(embedding)` of purchases | "Recommended for you" |
| Rules + similarity | `WHERE price, stock` then order by distance | Business constraints |

- Averaging mixes unrelated tastes. For users with varied interests, search per recent item or per cluster.

[⬆ Back to Top](#table-of-contents)

---

## 8. RAG and GenAI Integration

### 8.1 RAG retrieval

```mermaid
sequenceDiagram
    participant U as User
    participant A as App
    participant P as PostgreSQL
    participant L as LLM
    U->>A: Question
    A->>A: Embed question
    A->>P: Top 3 chunks by cosine distance
    P-->>A: Chunks under the threshold
    A->>L: Prompt with context
    L-->>U: Grounded answer with ids
```

```bash
cat > scripts/rag.py <<'EOF'
"""RAG: retrieve from PostgreSQL, build a grounded prompt, optionally ask a local LLM."""
import json, os, sys, urllib.request
from common import connect, embed

MAX_DISTANCE = 0.65     # tune per embedding model

question = sys.argv[1] if len(sys.argv) > 1 else "How do I restore the database to yesterday afternoon?"
qv = embed([question])[0]

with connect() as conn:
    rows = conn.execute(
        """WITH nearest AS MATERIALIZED (
               SELECT id, title, content, embedding <=> %s AS distance
               FROM documents ORDER BY distance LIMIT 3)
           SELECT id, title, content, distance FROM nearest
           WHERE distance < %s ORDER BY distance""", (qv, MAX_DISTANCE)).fetchall()

if not rows:
    sys.exit("No relevant context found - refusing to answer (this avoids hallucination).")

for i, title, _, d in rows:
    print(f"retrieved id={i} distance={d:.3f} {title}")

context = "\n".join(f"[{i}] {t}: {c}" for i, t, c, _ in rows)
prompt = ("Answer only from the context. Cite the ids. If the context is not enough, say so.\n\n"
          f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
print("\n===== PROMPT =====\n" + prompt)

url = os.getenv("OLLAMA_URL")
if url:
    body = json.dumps({"model": os.getenv("LLM_MODEL", "llama3.2:1b"),
                       "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(url + "/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        print("\n===== LLM ANSWER =====\n" + json.load(r)["response"])
EOF
```

```bash
python scripts/rag.py
python scripts/rag.py "What is the recipe for biryani?"
```

Confirmed:

```text
retrieved id=2 distance=0.456 Point-in-time recovery
retrieved id=1 distance=0.556 Backup policy
...
No relevant context found - refusing to answer (this avoids hallucination).
```

- The distance filter sits **outside** a `MATERIALIZED` CTE on purpose (see [section 10.6](#106-filtered-search-and-distance-thresholds)).
- For long documents, split into chunks of roughly 200 words with a small overlap, one row per chunk. This model truncates long input.

### 8.2 Semantic cache for LLM calls

```bash
cat > scripts/semantic_cache.py <<'EOF'
"""Semantic cache: reuse an earlier LLM answer when a new question means the same thing."""
from common import connect, embed

THRESHOLD = 0.20   # max cosine distance to count as "same question"

def lookup(conn, q):
    v = embed([q])[0]
    row = conn.execute("""SELECT question, answer, embedding <=> %s AS d
                          FROM llm_cache ORDER BY d LIMIT 1""", (v,)).fetchone()
    if row and row[2] < THRESHOLD:
        print(f"HIT  d={row[2]:.3f}  {q!r} -> reuse answer for {row[0]!r}")
    else:
        near = f"d={row[2]:.3f}" if row else "empty"
        print(f"MISS {near}  {q!r} -> call the LLM, then store")
        conn.execute("INSERT INTO llm_cache (question, answer, embedding) VALUES (%s,%s,%s)",
                     (q, "(LLM answer placeholder)", v))

with connect() as conn:
    conn.execute("TRUNCATE llm_cache")
    for q in ["How do I reset my password?",
              "How can I reset my password?",
              "What is the vacation allowance?"]:
        lookup(conn, q)
EOF
```

```bash
python scripts/semantic_cache.py
```

Confirmed:

```text
MISS empty  'How do I reset my password?' -> call the LLM, then store
HIT  d=0.008  'How can I reset my password?' -> reuse answer for 'How do I reset my password?'
MISS d=0.941  'What is the vacation allowance?' -> call the LLM, then store
```

- Keep the threshold strict. Questions that differ only by "not" or by a number can still be very close.
- Never share a cache across users who have different data permissions.

### 8.3 Optional: answer with a local LLM

⚠️ Not executed for this guide. Needs about 4 GB of free RAM and a multi-gigabyte download.

```bash
podman run -d --name ollama -p 127.0.0.1:11434:11434 -v ollamadata:/root/.ollama docker.io/ollama/ollama
podman exec ollama ollama pull llama3.2:1b
OLLAMA_URL=http://127.0.0.1:11434 python scripts/rag.py
```

- Expected: the same prompt, followed by an `LLM ANSWER` block. A small model may answer imperfectly.
- To use a hosted LLM instead, send the `prompt` variable to that provider's API.

[⬆ Back to Top](#table-of-contents)

---

## 9. Exact vs Approximate Search

| Point | Exact (no vector index) | Approximate (HNSW or IVFFlat) |
|---|---|---|
| How it works | Compares the query with every row | Visits only promising parts of the data |
| Recall | 100% | Below 100%, tunable |
| Latency growth | Linear with row count | Grows slowly |
| Extra storage | None | Index, often as large as the table |
| Writes | No extra cost | Index maintenance cost |
| With `WHERE` filters | Always correct | Filter applied after the index scan |
| Use when | Small tables, selective filters, ground truth | Large tables with latency targets |

- **Recall@10** = how many of the true 10 nearest rows the index returned, divided by 10.
- **Start exact.** Add an index only when measured latency is too high.

[⬆ Back to Top](#table-of-contents)

---

## 10. Indexing, Tuning and Benchmarking

### 10.1 HNSW and IVFFlat

```mermaid
flowchart TB
    subgraph HNSW: walk a layered graph
      H1[Sparse top layer] --> H2[Middle layer] --> H3[Dense bottom layer<br/>keep ef_search candidates]
    end
    subgraph IVFFlat: search a few clusters
      I1[Compare with cluster centres] --> I2[Pick nearest probes lists] --> I3[Scan vectors in those lists]
    end
```

| Point | HNSW | IVFFlat |
|---|---|---|
| Build | Slower | Much faster |
| Speed at the same recall | Usually better | Usually lower |
| Needs data before build | No | **Yes** (k-means training) |
| Build options | `m` (16), `ef_construction` (64) | `lists` |
| Query option | `hnsw.ef_search` (40) | `ivfflat.probes` (`sqrt(lists)`) |
| Data changes a lot | Handles it well | Rebuild when the distribution drifts |

- Starting `lists`: `rows / 1000` up to 1M rows, `sqrt(rows)` above that.

### 10.2 Load the benchmark data

100,000 synthetic vectors (seeded, clustered, 384 dimensions). They test speed and recall, **not** meaning.

```bash
cat > scripts/load_bench.py <<'EOF'
"""Synthetic, seeded, clustered vectors: 100,000 rows x 384 dims (no model needed)."""
import time
import numpy as np
from common import connect

N, DIM, LATENT, CLUSTERS, NQ = 100_000, 384, 32, 200, 100
rng = np.random.default_rng(42)
proj = rng.standard_normal((LATENT, DIM))
centers = rng.standard_normal((CLUSTERS, LATENT))

def make(n):
    z = centers[rng.integers(CLUSTERS, size=n)] + 0.7 * rng.standard_normal((n, LATENT))
    x = z @ proj + 0.5 * rng.standard_normal((n, DIM))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

data, queries = make(N), make(NQ)
cats = rng.integers(100, size=N)          # each value matches about 1% of rows

with connect() as conn, conn.cursor() as cur:
    cur.execute("DROP TABLE IF EXISTS bench, bench_queries")
    cur.execute("CREATE TABLE bench (id int, cat int, embedding vector(384))")
    cur.execute("CREATE TABLE bench_queries (qid int PRIMARY KEY, embedding vector(384))")
    t = time.time()
    with cur.copy("COPY bench (id, cat, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["int4", "int4", "vector"])
        for i in range(N):
            cp.write_row((i + 1, int(cats[i]), data[i]))
    cur.executemany("INSERT INTO bench_queries VALUES (%s,%s)", list(enumerate(queries, 1)))
    cur.execute("ALTER TABLE bench ADD PRIMARY KEY (id)")
    cur.execute("VACUUM ANALYZE bench")
    size = cur.execute("SELECT pg_size_pretty(pg_table_size('bench'))").fetchone()[0]
    print(f"loaded {N} rows in {time.time()-t:.1f}s, table size {size}")
EOF
```

```bash
python scripts/load_bench.py
```

Confirmed: `loaded 100000 rows`, table size `157 MB`.

### 10.3 Query plans and index validation

```bash
cat > sql/05_explain.sql <<'EOF'
DROP INDEX IF EXISTS bench_hnsw, bench_ivf, bench_half, bench_bit;

\echo '=== WITHOUT INDEX (exact) ==='
EXPLAIN (ANALYZE, BUFFERS, COSTS OFF)
SELECT id FROM bench ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10;

SET maintenance_work_mem = '512MB';
\timing on
CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops);
\timing off

\echo '=== WITH HNSW INDEX (approximate) ==='
EXPLAIN (ANALYZE, BUFFERS, COSTS OFF)
SELECT id FROM bench ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10;

\echo '=== Index NOT used: ordering by an expression ==='
EXPLAIN (COSTS OFF)
SELECT id FROM bench ORDER BY 1 - (embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1)) DESC LIMIT 10;

\echo '=== Index NOT used: operator does not match the operator class ==='
EXPLAIN (COSTS OFF)
SELECT id FROM bench ORDER BY embedding <-> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10;

SELECT pg_stat_force_next_flush();
SELECT indexrelname, idx_scan, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes WHERE relname = 'bench' ORDER BY 1;
EOF
```

```bash
psqlv < sql/05_explain.sql
```

Confirmed (shortened):

```text
WITHOUT INDEX   Parallel Seq Scan on bench        Buffers: shared hit=20016   Execution Time: 55.6 ms
WITH HNSW       Index Scan using bench_hnsw       Buffers: shared hit=524     Execution Time: 0.68 ms
ORDER BY 1 - distance DESC   -> Parallel Seq Scan  (expression, index ignored)
ORDER BY <-> on cosine index -> Parallel Seq Scan  (wrong operator class)
```

An index is used only when **all** of these are true:

- `ORDER BY` is the distance operator itself, ascending.
- There is a `LIMIT`.
- The operator matches the index operator class.
- The planner estimates the index is cheaper than a scan.

### 10.4 Create and tune indexes

```bash
cat > sql/06_tuning.sql <<'EOF'
DROP INDEX IF EXISTS bench_hnsw, bench_ivf, bench_half, bench_bit, bench_cat7;
SET maintenance_work_mem = '512MB';          -- graph should fit in memory
SET max_parallel_maintenance_workers = 2;    -- extra build workers

\echo '1) HNSW without blocking writes'
CREATE INDEX CONCURRENTLY bench_hnsw ON bench
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

\echo '2) Per-query tuning with SET LOCAL'
BEGIN;
SET LOCAL hnsw.ef_search = 100;
SELECT count(*) FROM (SELECT id FROM bench
    ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10) s;
COMMIT;
SHOW hnsw.ef_search;

\echo '3) Partial index for one hot filter value'
CREATE INDEX bench_cat7 ON bench USING hnsw (embedding vector_cosine_ops) WHERE cat = 7;
EXPLAIN (COSTS OFF) SELECT id FROM bench WHERE cat = 7
    ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10;
DROP INDEX bench_cat7;

\echo '4) IVFFlat: build AFTER loading data'
DROP INDEX bench_hnsw;
CREATE INDEX bench_ivf ON bench USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
ANALYZE bench;
SHOW ivfflat.probes;             -- -1 means sqrt(lists)
BEGIN;
SET LOCAL ivfflat.probes = 10;
EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) SELECT id FROM bench
    ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE qid = 1) LIMIT 10;
COMMIT;

\echo '5) Maintenance'
REINDEX INDEX CONCURRENTLY bench_ivf;
VACUUM ANALYZE bench;
SELECT indexrelid::regclass AS index, indisvalid FROM pg_index WHERE indrelid = 'bench'::regclass ORDER BY 1;
EOF
```

```bash
psqlv < sql/06_tuning.sql
```

Expected: the partial index plan shows `bench_cat7`, the last plan shows `bench_ivf`, and `indisvalid` is `t`.

- `CREATE INDEX CONCURRENTLY` keeps the table writable. If it fails, drop the `INVALID` index and retry.
- `SET LOCAL` changes a setting for one transaction only.
- Watch a build from a second terminal:

```bash
psqlv -c "SELECT phase, blocks_done, blocks_total, tuples_done, tuples_total FROM pg_stat_progress_create_index;"
```

### 10.5 Benchmark: latency, recall, build time, size

```bash
cat > scripts/benchmark.py <<'EOF'
"""Usage: python benchmark.py exact | hnsw | ivfflat | filtered | compact"""
import statistics, sys, time
from common import connect

K = 10
conn = connect()
queries = [r[0] for r in conn.execute("SELECT embedding FROM bench_queries ORDER BY qid")]

def run(sql):
    """Run every query vector; return result id lists and latencies in ms."""
    ids, ms = [], []
    for q in queries[:10]:                      # warm the cache
        conn.execute(sql, {"q": q}).fetchall()
    for q in queries:
        t = time.perf_counter()
        rows = conn.execute(sql, {"q": q}).fetchall()
        ms.append((time.perf_counter() - t) * 1000)
        ids.append([r[0] for r in rows])
    return ids, ms

def report(label, sql, truth):
    ids, ms = run(sql)
    recall = sum(len(set(a) & set(b)) for a, b in zip(ids, truth)) / sum(map(len, truth))
    print(f"{label:34} recall@10={recall:.3f}  rows={statistics.mean(map(len, ids)):4.1f}"
          f"  p50={statistics.median(ms):7.2f}ms  p95={sorted(ms)[94]:7.2f}ms")

def drop_indexes():
    conn.execute("DROP INDEX IF EXISTS bench_hnsw, bench_ivf, bench_half, bench_bit")

def build(name, ddl):
    conn.execute("SET maintenance_work_mem = '512MB'")
    t = time.time()
    conn.execute(ddl)
    size = conn.execute("SELECT pg_size_pretty(pg_relation_size(%s::regclass))", (name,)).fetchone()[0]
    print(f"\n{ddl}\n  build={time.time()-t:.1f}s  size={size}")

def exact_truth(where=""):
    conn.execute("SET enable_indexscan = off")
    truth, ms = run(f"SELECT id FROM bench {where} ORDER BY embedding <=> %(q)s LIMIT {K}")
    conn.execute("RESET enable_indexscan")
    return truth, ms

SQL = f"SELECT id FROM bench ORDER BY embedding <=> %(q)s LIMIT {K}"
step = sys.argv[1] if len(sys.argv) > 1 else "exact"

if step == "exact":
    drop_indexes()
    truth, ms = exact_truth()
    print(f"exact (no vector index)  recall@10=1.000  p50={statistics.median(ms):.2f}ms  p95={sorted(ms)[94]:.2f}ms")

elif step == "hnsw":
    drop_indexes()
    truth, _ = exact_truth()
    for m, efc in [(8, 32), (16, 64), (32, 128)]:
        conn.execute("DROP INDEX IF EXISTS bench_hnsw")
        build("bench_hnsw", f"CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops) WITH (m={m}, ef_construction={efc})")
        for ef in [10, 40, 100, 200]:
            conn.execute(f"SET hnsw.ef_search = {ef}")
            report(f"  hnsw m={m} ef_search={ef}", SQL, truth)

elif step == "ivfflat":
    drop_indexes()
    truth, _ = exact_truth()
    build("bench_ivf", "CREATE INDEX bench_ivf ON bench USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)")
    for p in [1, 5, 10, 20, 50]:
        conn.execute(f"SET ivfflat.probes = {p}")
        report(f"  ivfflat lists=100 probes={p}", SQL, truth)

elif step == "filtered":
    drop_indexes()
    where = "WHERE cat = 7"
    truth, _ = exact_truth(where)
    build("bench_hnsw", "CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops)")
    sql = f"SELECT id FROM bench {where} ORDER BY embedding <=> %(q)s LIMIT {K}"
    for mode in ["off", "strict_order", "relaxed_order"]:
        conn.execute(f"SET hnsw.iterative_scan = {mode}")
        report(f"  1% filter, iterative={mode}", sql, truth)
    conn.execute("RESET hnsw.iterative_scan")
    conn.execute("CREATE INDEX bench_cat ON bench (cat)")
    conn.execute("ANALYZE bench")
    report("  1% filter + B-tree on cat", sql, truth)
    conn.execute("DROP INDEX bench_cat")

    print("\nDistance threshold (nothing is this close):")
    truth_q = queries
    naive = f"SELECT id FROM bench WHERE embedding <=> %(q)s < 0.01 ORDER BY embedding <=> %(q)s LIMIT {K}"
    cte = f"""WITH n AS MATERIALIZED (SELECT id, embedding <=> %(q)s AS d FROM bench ORDER BY d LIMIT {K})
              SELECT id FROM n WHERE d < 0.01 ORDER BY d"""
    for label, s in [("  WHERE distance < x", naive), ("  materialized CTE", cte)]:
        _, ms = run(s)
        print(f"{label:34} p50={statistics.median(ms):7.2f}ms")

elif step == "compact":
    drop_indexes()
    truth, _ = exact_truth()
    build("bench_half", "CREATE INDEX bench_half ON bench USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)")
    report("  halfvec hnsw ef_search=40",
           f"SELECT id FROM bench ORDER BY embedding::halfvec(384) <=> %(q)s::halfvec(384) LIMIT {K}", truth)
    conn.execute("DROP INDEX bench_half")
    build("bench_bit", "CREATE INDEX bench_bit ON bench USING hnsw ((binary_quantize(embedding)::bit(384)) bit_hamming_ops)")
    conn.execute("SET hnsw.ef_search = 200")
    bq = "SELECT id, embedding FROM bench ORDER BY binary_quantize(embedding)::bit(384) <~> binary_quantize(%(q)s) LIMIT {n}"
    report("  binary, no re-rank", bq.format(n=K), truth)
    report("  binary, re-rank top 200",
           f"SELECT id FROM ({bq.format(n=200)}) s ORDER BY embedding <=> %(q)s LIMIT {K}", truth)
EOF
```

```bash
python scripts/benchmark.py exact
python scripts/benchmark.py hnsw
python scripts/benchmark.py ivfflat
```

**Confirmed results** (100k rows, 1 vCPU, 100 queries, warm cache, client-side timing). Your timings will differ.

| Method | Build | Index size | Setting | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Exact | none | 0 | | 1.000 | 54.07 | 65.80 |
| HNSW m=8, efc=32 | 10.6 s | 195 MB | ef_search=40 | 0.827 | 0.50 | 0.71 |
| HNSW m=16, efc=64 | 24.6 s | 195 MB | ef_search=10 | 0.916 | 0.33 | 0.44 |
| HNSW m=16, efc=64 | 24.6 s | 195 MB | ef_search=40 | 0.995 | 0.53 | 0.67 |
| HNSW m=16, efc=64 | 24.6 s | 195 MB | ef_search=100 | 0.998 | 0.67 | 1.00 |
| HNSW m=32, efc=128 | 69.1 s | 203 MB | ef_search=40 | 0.998 | 0.59 | 0.85 |
| IVFFlat lists=100 | 1.2 s | 157 MB | probes=1 | 0.924 | 0.36 | 0.53 |
| IVFFlat lists=100 | 1.2 s | 157 MB | probes=10 | 0.992 | 2.15 | 2.55 |
| IVFFlat lists=100 | 1.2 s | 157 MB | probes=50 | 1.000 | 10.56 | 11.28 |

How to read it:

- Both index types were far faster than exact search.
- The default HNSW build (`m=16`) was the best balance here.
- HNSW builds are not deterministic: `m=8, ef_search=40` gave 0.83 in one run and 0.89 in another.
- IVFFlat looks unusually strong because the synthetic data is neatly clustered. Test with real embeddings before choosing.

### 10.6 Filtered search and distance thresholds

```bash
python scripts/benchmark.py filtered
```

Confirmed (`WHERE cat = 7`, about 1% of rows):

| Setting | Recall@10 | Rows returned (avg) | p50 ms |
|---|---|---|---|
| `iterative_scan = off` | 0.043 | 0.4 | 0.55 |
| `strict_order` (1.0 default) | 0.831 | 10 | 7.06 |
| `relaxed_order` | 0.938 | 10 | 6.95 |

| Distance threshold form | p50 ms |
|---|---|
| `WHERE distance < 0.01 ORDER BY distance LIMIT 10` | 53.79 |
| `MATERIALIZED` CTE, filter outside | 0.54 |

- With filtering off the iterative scan, queries silently return too few rows.
- A distance condition inside an index query keeps scanning while it looks for matches. Use the CTE form.
- Options for filters: B-tree on the filter column (planner may pick exact search for very selective values), partial HNSW index for a few hot values, partitioning for many values or tenants.
- With `relaxed_order`, re-sort in an outer query (`ORDER BY distance + 0`).

### 10.7 Smaller indexes: halfvec and binary quantization

```bash
python scripts/benchmark.py compact
```

Confirmed:

| Index | Build | Size | Recall@10 | p50 ms |
|---|---|---|---|---|
| `vector` HNSW (baseline) | 24.6 s | 195 MB | 0.995 | 0.53 |
| `halfvec` HNSW | 22.7 s | 112 MB | 0.996 | 0.49 |
| Binary, no re-rank | 16.0 s | 33 MB | 0.511 | 1.18 |
| Binary, re-rank top 200 | 16.0 s | 33 MB | 0.999 | 1.14 |

- Both are **expression indexes**: the query must use exactly the same expression.
- Binary quantization needs re-ranking. Binary results used `ef_search = 200`.

[⬆ Back to Top](#table-of-contents)

---

## 11. Best Practices, Limitations and Tricks

### 11.1 Advantages

- Vectors live next to business data: joins, filters, transactions, backups, replication and security all work.
- No separate vector database to sync.

### 11.2 Limitations

- Approximate indexes can miss rows.
- Large HNSW indexes want to be in memory; builds are memory and CPU hungry.
- Heavy updates and deletes make HNSW vacuum slow.
- Scaling is mainly vertical, plus read replicas; sharding needs extra tooling.
- Changing the embedding model means re-embedding every row.

### 11.3 Best practices and tricks

- Bulk load with `COPY ... FORMAT BINARY`, **then** build indexes.
- Tune query-time settings (`ef_search`, `probes`) before rebuilding with bigger build settings.
- Keep `ef_search` at least as large as your `LIMIT`.
- Normalise vectors, then inner product can replace cosine.
- Monitor recall on real queries by comparing with `SET LOCAL enable_indexscan = off`.
- Before vacuuming a large HNSW table, `REINDEX INDEX CONCURRENTLY` first.
- For a new model, add a second column, backfill, index, switch queries, then drop the old column.
- Use row-level security for multi-user RAG so retrieval cannot leak documents.

[⬆ Back to Top](#table-of-contents)

---

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `extension "vector" is not available` | Plain `postgres` image | Use the `pgvector/pgvector` image in 3.1 |
| Container exits at start | Volume mounted at old `/data` path or reused from another major | `podman logs pgv19`; mount at `/var/lib/postgresql` |
| `address already in use` | Port 5439 taken | `ss -ltnp \| grep 5439`; change `-p` and `PGPORT` |
| `could not resize shared memory segment` | `/dev/shm` too small | Recreate with larger `--shm-size` |
| `hnsw graph no longer fits into maintenance_work_mem` | Low build memory | Raise `maintenance_work_mem` within available RAM |
| `expected 384 dimensions, not N` | Different model | Use one model per column |
| Index not used | See 10.3 | Fix `ORDER BY`, `LIMIT`, operator class |
| Fewer rows than `LIMIT` | Filtering, or IVFFlat probes too low | Iterative scan, more probes |
| Poor IVFFlat recall | Built on empty or tiny table | Drop and rebuild after loading |
| `newuidmap` or subuid errors | Rootless mapping missing | See 2.3 |
| `WARN ... "/" is not a shared mount` | WSL mount setting | `sudo mount --make-rshared /` |
| Container stops after closing terminal | No lingering | `loginctl enable-linger "$USER"` |
| WSL slow or process killed | Low memory | Raise `memory=` in `.wslconfig`, then `wsl --shutdown` |
| Model download fails | Proxy or firewall | Set `HTTPS_PROXY`, or set `MODEL_PATH` to a local model folder |
| `Connection refused` from Python | Container stopped | `podman start pgv19` |

[⬆ Back to Top](#table-of-contents)

---

## 13. Cheat Sheet

```sql
CREATE EXTENSION vector;
ALTER TABLE t ADD COLUMN embedding vector(384);
SELECT * FROM t ORDER BY embedding <=> $1 LIMIT 10;                 -- cosine
CREATE INDEX ON t USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON t USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
SET hnsw.ef_search = 100;
SET hnsw.iterative_scan = relaxed_order;
SET ivfflat.probes = 10;
SELECT pg_size_pretty(pg_relation_size('index_name'));
ALTER EXTENSION vector UPDATE;
```

```bash
podman start pgv19        # start
podman stop pgv19         # stop
podman logs -f pgv19      # logs
podman stats --no-stream  # resource use
```

[⬆ Back to Top](#table-of-contents)

---

## 14. Final Validation

```bash
psqlv -c "SELECT (SELECT count(*) FROM documents) AS docs,
                 (SELECT count(*) FROM products)  AS products,
                 (SELECT count(*) FROM bench)     AS bench,
                 (SELECT extversion FROM pg_extension WHERE extname='vector') AS pgvector;"
```

Expected:

```text
 docs | products | bench  | pgvector
   18 |       24 | 100000 | 1.0.0
```

Checklist:

- [ ] PostgreSQL 19 runs in rootless Podman
- [ ] Semantic and hybrid search return sensible results
- [ ] Recommendations and RAG retrieval work
- [ ] `EXPLAIN` shows the vector index being used
- [ ] You have your own recall and latency numbers

[⬆ Back to Top](#table-of-contents)

---

## 15. Cleanup

⚠️ This deletes the lab data. Images are removed only for this PoC.

```bash
deactivate 2>/dev/null
podman rm -f pgv19 ollama 2>/dev/null
podman volume rm pgv19data ollamadata 2>/dev/null
podman rmi docker.io/pgvector/pgvector:1.0.0-pg19-trixie docker.io/ollama/ollama 2>/dev/null
cd ~ && rm -rf ~/pgvector-poc
rm -rf /tmp/fastembed_cache
```

- Skip the `ollama` names if you had your own Ollama setup with the same names.

Verify:

```bash
podman ps -a; podman volume ls; podman images
```

Expected: no `pgv19` container, volume or image.

[⬆ Back to Top](#table-of-contents)

---

## 16. References

- [pgvector README](https://github.com/pgvector/pgvector)
- [pgvector changelog](https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md)
- [pgvector image tags](https://hub.docker.com/r/pgvector/pgvector/tags)


[⬆ Back to Top](#table-of-contents)
