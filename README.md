# FlashMall — MCP & Context-Engineering E-Commerce Shopping Agent Platform

**A high-reliability e-commerce transaction engine with an MCP-driven, context-engineered multi-turn shopping-guide agent.**

FlashMall is a full-stack reference system that pairs hard distributed-systems guarantees (idempotent checkout, optimistic-lock stock deduction, transactional outbox) with a LangGraph-based conversational shopping assistant. The agent discovers and calls its tools over a **standard JSON-RPC 2.0 MCP server/client** and manages long conversations through a **four-tier priority token-budget ContextManager**, so it can search, compare, bundle for discounts, and place orders behind a human-in-the-loop confirmation gate without context bloat or cross-category pollution.

It runs offline out of the box (SQLite + in-memory search + local cache) and scales to a real 5-container stack (PostgreSQL 16 · Redis 7.4 · Elasticsearch 8.15 · FastAPI · Streamlit).

---

## Highlights

| Layer | What it does |
| :--- | :--- |
| **Hybrid search** | ES BM25 + 256-d dense-vector kNN recall fused with reciprocal-rank fusion (RRF), facet filtering, Chinese/English synonym expansion, and business-aware reranking. Graceful in-memory fallback (`rank_bm25` + NumPy cosine). |
| **Transactional outbox** | Price/stock/visibility changes commit atomically with an `OutboxEvent` in one DB transaction; a background relay pushes to Elasticsearch and invalidates the Redis detail cache, with retry and dead-letter handling. |
| **Idempotent checkout** | Redis `SET NX EX` idempotency slot **plus** a DB `UNIQUE(idempotency_key)` backstop. 100 concurrent identical submissions create exactly one order. |
| **Zero-oversell** | `Product.version` optimistic-lock CAS with ordered (deadlock-free) product updates. 80 concurrent buyers competing for 20 units yield exactly 20 orders. |
| **Promotion engine** | Global best-combination coupon solver: stackable groups, cross-group stacking, exclusive-coupon comparison, and "spend-more-to-save-more" add-on suggestions. |
| **Shopping agent** | LangGraph `StateGraph` + `MemorySaver`: multi-turn slot inheritance, category-switch reset, comparison, cart/coupon bundling, and HITL order confirmation via `interrupt`. |
| **Loop guard** | Tool-call dead-loop protection: per-turn call budget circuit breaker + duplicate-call deduplication by canonical signature. |
| **MCP server & client** | Standard **JSON-RPC 2.0** MCP protocol: `initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, with spec-compliant error codes (e.g. `-32601`). Exposes 5 tools and 3 resources; the agent discovers and calls tools dynamically over the client instead of hard-coding them. |
| **Context engineering** | Four-tier priority token budget (system prompt / current request / recent turns / folded history) under a hard **900-token** cap, progressive tool-output pruning (compact cards), and cross-category window isolation — 88%+ token reduction over 10 turns with zero category pollution. |

---

## Architecture

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │                        Streamlit UI (:8503)                  │
                 │   hybrid search · price-sync workbench · checkout · agent    │
                 └───────────────────────────────┬──────────────────────────────┘
                                                 │ REST
                 ┌───────────────────────────────▼──────────────────────────────┐
                 │                       FastAPI backend (:8002)                 │
                 │  /products/search · /cart · /checkout · /agent/chat · /metrics│
                 └───┬───────────────┬───────────────────────┬──────────────────┘
                     │               │                       │
        ┌────────────▼───┐  ┌────────▼────────┐   ┌──────────▼───────────┐
        │  Hybrid search │  │ Checkout engine │   │ LangGraph agent      │
        │  BM25 + kNN    │  │ idempotent +    │   │ slots · compare ·    │
        │  RRF · facets  │  │ optimistic CAS  │   │ add-on · HITL gate   │
        └───────┬────────┘  └────────┬────────┘   └──────────┬───────────┘
                │                    │                       │
        ┌───────▼────────────────────▼───────────────────────▼───────────┐
        │                 PostgreSQL  (source of truth)                  │
        │        products · coupons · cart · orders · outbox_events      │
        └───────────────┬────────────────────────────────┬───────────────┘
                        │ transactional outbox           │
                 ┌──────▼──────┐                  ┌───────▼───────┐
                 │  Outbox     │  relay + retry   │     Redis     │
                 │  relay      │─────────────────▶│  cache / idem │
                 └──────┬──────┘                  └───────────────┘
                        │ upsert / delete
                 ┌──────▼────────────────────┐
                 │  Elasticsearch 8 (index)   │
                 │  BM25 + dense_vector kNN   │
                 └───────────────────────────┘
```

The outbox relay is the single writer that keeps Elasticsearch and the Redis cache eventually consistent with Postgres, so no service ever performs a "write DB then publish" two-phase without atomicity.

---

## Project layout

```
FlashMall/
├── Dockerfile                     # API image (port 8002)
├── docker-compose.yml             # 5-container full stack
├── .env.example                   # environment template (LLM key blank)
├── pyproject.toml
├── src/
│   ├── core/config.py             # settings (env-driven)
│   ├── db/
│   │   ├── models.py              # Product · Coupon · CartItem · Order · OutboxEvent
│   │   └── database.py            # engine + 30-product / 6-coupon seed catalog
│   ├── search/hybrid_search.py    # BM25 + vector RRF, facets, synonym expansion, rerank
│   ├── sync/outbox_relay.py       # transactional outbox relay + product cache
│   ├── trade/                     # cart · promotion solver · idempotent checkout
│   ├── mcp/protocol.py            # JSON-RPC 2.0 MCP server + client (tools/resources)
│   ├── agent/
│   │   ├── shopping_agent.py      # LangGraph agent (tool discovery over MCP client)
│   │   ├── context_manager.py     # 4-tier token budget · pruning · category isolation
│   │   └── loop_guard.py          # tool-call circuit breaker + dedupe
│   └── api/                       # FastAPI app + schemas (+ /mcp/rpc endpoint)
├── ui/                            # Streamlit marketplace & shopping workbench
├── evals/                         # search-outbox, trade, and 30-task agent benchmarks
└── tests/                         # unit + FastAPI end-to-end tests
```

---

## Quick start

### Option A — Full Docker stack

```bash
cp .env.example .env          # optionally set LLM_API_KEY for reply polishing
docker compose up -d --build
```

| Service | URL |
| :--- | :--- |
| API docs (Swagger) | http://localhost:8002/docs |
| Health / modes | http://localhost:8002/health |
| Streamlit UI | http://localhost:8503 |
| Elasticsearch | http://localhost:9200 |
| PostgreSQL | `localhost:5432` (db/user `flashmall`) |
| Redis | `localhost:6381` |

### Option B — Local, no Docker (offline fallback)

Every subsystem degrades gracefully when its service is unreachable, so you can run and test with no containers:

```bash
pip install -e ".[dev]"      # or: uv sync
PYTHONPATH=. pytest -q
PYTHONPATH=. uvicorn src.api.app:app --port 8002
```

With no PostgreSQL/Redis/ES running, `/health` reports `db_mode: sqlite_memory`, `search_mode: memory_fallback`, and cache `memory_fallback`.

---

## API surface

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness + active backend modes |
| `POST` | `/api/v1/products/search` | Hybrid faceted search |
| `GET` | `/api/v1/products/{id}` | Product detail (Redis-cached) |
| `PATCH` | `/api/v1/admin/products/{id}` | Update price/stock/visibility via outbox |
| `POST` | `/api/v1/admin/outbox/relay` | Force a relay drain |
| `GET`/`DELETE` | `/api/v1/cart/{user_id}` | Read / clear cart |
| `POST`/`PUT` | `/api/v1/cart/items` | Add / set cart line |
| `POST` | `/api/v1/checkout/token` | Issue one-shot idempotency token |
| `POST` | `/api/v1/checkout` | Idempotent, zero-oversell checkout |
| `GET` | `/api/v1/orders` | List orders |
| `POST` | `/api/v1/agent/chat` | Multi-turn shopping agent |
| `POST` | `/api/v1/agent/confirm` | Resume a HITL order confirmation |
| `POST` | `/mcp/rpc` | **MCP JSON-RPC 2.0 endpoint** (`initialize` / `tools/list` / `tools/call` / `resources/read`) |
| `GET` | `/api/v1/mcp/tools` | List MCP-exposed tool schemas (convenience view) |
| `GET` | `/api/v1/metrics` | Outbox / checkout / agent / MCP / context telemetry |

---

## Evaluation summary

All numbers are reproduced from the five benchmark scripts in `evals/` (see reproduce commands below).

**Hybrid search** — 40 natural-language queries, no facet filters, all 30 products competing:

| Configuration | Recall@5 | NDCG@5 | MRR@5 |
| :--- | :---: | :---: | :---: |
| Keyword BM25 (baseline) | 97.50% | 93.51% | 92.25% |
| + slang synonym expansion | 100.00% | 95.48% | 93.96% |
| + 256-d vector recall (RRF) | 100.00% | 93.21% | 90.83% |
| **+ business / phrase rerank (Full Hybrid)** | **100.00%** | **96.62%** | **95.50%** |

**Outbox sync** — 30 price changes + cache invalidation: **100% (30/30)** DB↔ES consistency, P50 **1008 ms**, P99 **1027 ms** (dominated by the Elasticsearch ~1 s refresh interval in the live stack).

**Checkout reliability:**

| Scenario | Result |
| :--- | :--- |
| Coupon solver (8 boundary cases) | 8/8 |
| 100 concurrent identical idempotency keys | 1 order, 99 replays, stock −1 |
| 80 concurrent buyers vs 20 units | 20 sold, 60 rejected, 0 oversold |

**Shopping agent** — 30-task end-to-end suite: **30/30 (100%)**, HITL unauthorized orders prevented: **0 leaks**. (The last remaining failure from the previous version — a category-disambiguation case — is now fixed by trailing-head-noun category resolution.)

**MCP protocol & context engineering** — 10-turn, 3-category long conversation:

| Dimension | Result |
| :--- | :---: |
| MCP JSON-RPC 2.0 compliance (6 checks) | **6/6 (100%)** — 5 tools / 3 resources |
| Context token compression over 10 turns | 29090 → 3357 tokens (**−88.46%**) |
| Token hard-budget compliance (≤900 tok) | **10/10 (100%)** |
| Progressive tool-output pruning (compact cards) | 1703 chars avoided (**−28.06%**) |
| Cross-category pollution (3 switches) | **0** events (**0.00%**) |
| Coreference resolution + category disambiguation | **3/3** + disambiguation **True** |
| HITL confirmation hold at conversation end | **True** (zero unauthorized checkout) |

---

## Reproduce the benchmarks

```bash
PYTHONPATH=. python -m pytest tests/ -q
PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m evals.bench_search_and_outbox
PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m evals.bench_trade_idempotency
PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m evals.eval_shopping_agent
PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m evals.eval_mcp_and_context
```

The eval scripts default to the offline fallback so they run without Docker; inside the compose stack the same code paths use PostgreSQL, Elasticsearch, and Redis.

---

## Configuration

All settings are environment-driven (`src/core/config.py`). Copy `.env.example` to `.env`:

```dotenv
DATABASE_URL=postgresql+psycopg2://flashmall:flashmall_pwd@127.0.0.1:5432/flashmall
REDIS_URL=redis://127.0.0.1:6381/0
ES_URL=http://127.0.0.1:9200

# Optional: enable LLM reply polishing in the agent (leave blank to run fully offline)
LLM_API_KEY=
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

The LLM layer is optional. With `LLM_API_KEY` empty, the agent runs entirely on deterministic logic.

---

## Tech stack

Python 3.11+ · FastAPI · Pydantic v2 · SQLAlchemy 2 · PostgreSQL 16 · Redis 7.4 · Elasticsearch 8.15 · LangGraph · LangChain Core · rank-bm25 · NumPy · Streamlit · Docker Compose.
