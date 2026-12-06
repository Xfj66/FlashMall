import hashlib
import json
import math
import re
import threading
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sqlalchemy import select

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Product

TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]+")

# 电商选品口语 -> 标准属性与商品词扩展词典
ECOMMERCE_SYNONYM_MAP: dict[str, list[str]] = {
    "敲代码": ["写代码", "编程", "开发", "程序员", "轻薄本", "机械键盘", "4K显示器"],
    "写代码": ["编程", "开发", "程序员", "IDE", "PyCharm", "VSCode"],
    "码农": ["程序员", "写代码", "编程", "静音", "大内存"],
    "笔记本": ["轻薄本", "游戏本", "电脑", "laptop"],
    "电脑": ["轻薄本", "游戏本", "笔记本"],
    "隔音": ["降噪耳机", "主动降噪", "静音", "图书馆"],
    "降噪": ["主动降噪", "降噪耳机", "头戴式", "入耳式"],
    "不吵": ["静音", "降噪", "静音轴", "宿舍", "办公室"],
    "安静": ["静音", "无风扇", "剪刀脚", "静音轴", "宿舍"],
    "宿舍": ["静音", "性价比", "学生党", "不扰邻"],
    "续航": ["长续航", "大电池", "充电宝", "小时", "mAh"],
    "出差": ["便携", "轻薄", "氮化镓", "充电宝", "可上飞机"],
    "打游戏": ["游戏本", "电竞", "独显", "RTX4060", "高刷", "180Hz", "游戏鼠标"],
    "拍照": ["徕卡", "影像", "潜望长焦", "红枫原色", "旗舰手机"],
    "手机": ["旗舰手机", "5G手机", "直屏", "大电池"],
    "外接屏": ["显示器", "4K显示器", "2K显示器", "Type-C一线连"],
    "一线连": ["Type-C", "反向充电", "显示器", "扩展坞"],
    "接口不够": ["扩展坞", "转接头", "Type-C", "HDMI", "网口"],
    "扩容": ["固态硬盘", "SSD", "2TB", "PCIe"],
    "跑步": ["运动耳机", "骨传导", "防水", "开放式"],
    "便宜": ["性价比", "学生党", "预算"],
}


def tokenize_cn_en(text: str) -> list[str]:
    """中英文混合分词：保留英文型号/容量（如 RTX4060 / 32G / 4K），中文输出单字+双字 N-gram。"""
    tokens: list[str] = []
    for seg in TOKEN_SPLIT_RE.findall(text.lower()):
        if re.fullmatch(r"[a-z0-9_.\-]+", seg):
            tokens.append(seg)
        else:
            chars = list(seg)
            tokens.extend(chars)
            if len(chars) >= 2:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class DeterministicProductEmbedder:
    """256 维确定性本地稠密向量编码器（L2 归一化），兼容 ES dense_vector cosine kNN。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_cn_en(text)
        if not tokens:
            vec[0] = 1e-6
            return vec.tolist()
        for tok in tokens:
            weight = 1.65 if len(tok) >= 2 else 0.65
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1e-6
        return vec.tolist()


class ProductSearchFilter(BaseModel):
    category: str | None = None
    brand: str | None = None
    min_price_cents: int | None = None
    max_price_cents: int | None = None
    min_rating: float | None = None
    in_stock_only: bool = True
    only_active: bool = True


class ProductSearchHit(BaseModel):
    product_id: int
    sku: str
    title: str
    brand: str
    category: str
    price_cents: int
    stock: int
    sales_count: int
    rating: float
    specs: dict[str, Any] = Field(default_factory=dict)
    tags: str = ""
    description: str = ""
    bm25_score: float = 0.0
    vector_score: float = 0.0
    final_score: float = 0.0


class ProductSearchResponse(BaseModel):
    query: str
    expanded_query: str
    search_mode: str
    total_hits: int
    hits: list[ProductSearchHit] = Field(default_factory=list)
    facets: dict[str, dict[str, int]] = Field(default_factory=dict)


def product_to_index_doc(p: Product, embedder: DeterministicProductEmbedder) -> dict[str, Any]:
    specs = json.loads(p.specs_json) if p.specs_json else {}
    specs_text = " ".join(f"{k} {v}" for k, v in specs.items())
    full_text = f"{p.title} {p.brand} {p.category} {p.tags} {specs_text} {p.description}"
    return {
        "product_id": p.id,
        "sku": p.sku,
        "title": p.title,
        "brand": p.brand,
        "category": p.category,
        "price_cents": p.price_cents,
        "stock": p.stock,
        "sales_count": p.sales_count,
        "rating": p.rating,
        "specs": specs,
        "tags": p.tags,
        "description": p.description,
        "is_active": p.is_active,
        "version": p.version,
        "search_text": full_text,
        "embedding": embedder.embed(full_text),
    }


class HybridProductSearchEngine:
    """
    电商混合分面检索引擎：
    - 生产模式：直连 Elasticsearch 8（原生 BM25 multi_match + 256维 kNN 向量检索 + 分面过滤）；
    - 离线/单测模式：线程安全内存双路引擎（BM25Okapi + 矩阵余弦检索 + 精确分面），接口 100% 一致。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        index_name: str | None = None,
        prefer_local_fallback: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.index_name = index_name or self.settings.es_index
        self.embedder = DeterministicProductEmbedder(dim=self.settings.vector_dim)

        self.es, self.search_mode = self._init_es(prefer_fallback=prefer_local_fallback)
        self._lock = threading.RLock()
        self._local_docs: dict[int, dict[str, Any]] = {}
        self._local_bm25_ids: list[int] = []
        self._local_bm25: BM25Okapi | None = None

        if self.es is not None:
            self._ensure_es_index()

    def _init_es(self, *, prefer_fallback: bool) -> tuple[Any | None, str]:
        if prefer_fallback:
            return None, "memory_fallback"
        try:
            from elasticsearch import Elasticsearch

            client = Elasticsearch(hosts=[self.settings.es_url], request_timeout=3)
            if client.ping():
                return client, "elasticsearch"
        except Exception:
            pass
        return None, "memory_fallback"

    def _ensure_es_index(self) -> None:
        assert self.es is not None
        if self.es.indices.exists(index=self.index_name):
            return
        mapping = {
            "mappings": {
                "properties": {
                    "product_id": {"type": "integer"},
                    "sku": {"type": "keyword"},
                    "title": {"type": "text"},
                    "brand": {"type": "keyword"},
                    "category": {"type": "keyword"},
                    "price_cents": {"type": "integer"},
                    "stock": {"type": "integer"},
                    "sales_count": {"type": "integer"},
                    "rating": {"type": "float"},
                    "tags": {"type": "text"},
                    "description": {"type": "text"},
                    "search_text": {"type": "text"},
                    "is_active": {"type": "boolean"},
                    "version": {"type": "integer"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.settings.vector_dim,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            }
        }
        self.es.indices.create(index=self.index_name, body=mapping)

    def _rebuild_local_bm25(self) -> None:
        self._local_bm25_ids = list(self._local_docs.keys())
        if not self._local_bm25_ids:
            self._local_bm25 = None
            return
        corpus = [
            tokenize_cn_en(
                f"{self._local_docs[pid]['title']} {self._local_docs[pid]['title']} "
                f"{self._local_docs[pid]['tags']} {self._local_docs[pid]['brand']} "
                f"{self._local_docs[pid]['description']}"
            )
            for pid in self._local_bm25_ids
        ]
        self._local_bm25 = BM25Okapi(corpus)

    def upsert_document(self, doc: dict[str, Any], *, refresh: bool = True) -> None:
        """写入或更新单个商品文档至 ES 与本地镜像（供 Outbox Relay 调用）。"""
        pid = int(doc["product_id"])
        if "embedding" not in doc or not doc["embedding"]:
            specs_text = " ".join(f"{k} {v}" for k, v in doc.get("specs", {}).items())
            full_text = f"{doc['title']} {doc['brand']} {doc['category']} {doc.get('tags', '')} {specs_text} {doc.get('description', '')}"
            doc = {**doc, "search_text": full_text, "embedding": self.embedder.embed(full_text)}

        if self.es is not None:
            self.es.index(
                index=self.index_name,
                id=str(pid),
                document=doc,
                refresh="wait_for" if refresh else False,
            )
        with self._lock:
            self._local_docs[pid] = doc
            if self.es is None:
                self._rebuild_local_bm25()

    def delete_document(self, product_id: int, *, refresh: bool = True) -> None:
        if self.es is not None:
            try:
                self.es.delete(
                    index=self.index_name,
                    id=str(product_id),
                    refresh="wait_for" if refresh else False,
                )
            except Exception:
                pass
        with self._lock:
            self._local_docs.pop(int(product_id), None)
            if self.es is None:
                self._rebuild_local_bm25()

    def sync_all_from_db(self, db: DatabaseManager) -> int:
        """全量从数据库构建商品搜索索引。"""
        with db.get_session() as session:
            products = session.scalars(select(Product).order_by(Product.id)).all()

        docs = [product_to_index_doc(p, self.embedder) for p in products]
        if self.es is not None:
            for d in docs:
                self.es.index(index=self.index_name, id=str(d["product_id"]), document=d)
            self.es.indices.refresh(index=self.index_name)

        with self._lock:
            self._local_docs = {int(d["product_id"]): d for d in docs}
            if self.es is None:
                self._rebuild_local_bm25()
        return len(docs)

    def get_indexed_document(self, product_id: int) -> dict[str, Any] | None:
        """查询当前搜索引擎中的最新商品快照（用于 Outbox 一致性校验）。"""
        if self.es is not None:
            try:
                resp = self.es.get(index=self.index_name, id=str(product_id))
                return dict(resp["_source"])
            except Exception:
                return None
        with self._lock:
            doc = self._local_docs.get(int(product_id))
            return dict(doc) if doc is not None else None

    @staticmethod
    def expand_query_synonyms(query: str) -> str:
        """将电商口语需求扩展为标准商品属性词，提升模糊需求召回率。"""
        extra: list[str] = []
        for slang, expansions in ECOMMERCE_SYNONYM_MAP.items():
            if slang in query:
                extra.extend(expansions)
        if not extra:
            return query.strip()
        dedup = list(dict.fromkeys(extra))
        return f"{query.strip()} {' '.join(dedup[:8])}"

    @staticmethod
    def _matches_filter(doc: dict[str, Any], f: ProductSearchFilter) -> bool:
        if f.only_active and not doc.get("is_active", True):
            return False
        if f.in_stock_only and int(doc.get("stock", 0)) <= 0:
            return False
        if f.category and doc.get("category") != f.category:
            return False
        if f.brand and doc.get("brand") != f.brand:
            return False
        price = int(doc.get("price_cents", 0))
        if f.min_price_cents is not None and price < f.min_price_cents:
            return False
        if f.max_price_cents is not None and price > f.max_price_cents:
            return False
        if f.min_rating is not None and float(doc.get("rating", 0.0)) < f.min_rating:
            return False
        return True

    @staticmethod
    def _build_es_filters(f: ProductSearchFilter) -> list[dict[str, Any]]:
        clauses: list[dict[str, Any]] = []
        if f.only_active:
            clauses.append({"term": {"is_active": True}})
        if f.in_stock_only:
            clauses.append({"range": {"stock": {"gt": 0}}})
        if f.category:
            clauses.append({"term": {"category": f.category}})
        if f.brand:
            clauses.append({"term": {"brand": f.brand}})
        price_range: dict[str, int] = {}
        if f.min_price_cents is not None:
            price_range["gte"] = f.min_price_cents
        if f.max_price_cents is not None:
            price_range["lte"] = f.max_price_cents
        if price_range:
            clauses.append({"range": {"price_cents": price_range}})
        if f.min_rating is not None:
            clauses.append({"range": {"rating": {"gte": f.min_rating}}})
        return clauses

    def search(
        self,
        query: str,
        *,
        filters: ProductSearchFilter | None = None,
        top_k: int = 5,
        sort_by: str = "relevance",  # relevance | price_asc | price_desc | sales_desc
        enable_synonym_expansion: bool = True,
        enable_vector: bool = True,
        enable_business_rerank: bool = True,
    ) -> ProductSearchResponse:
        """
        执行可配置消融的电商混合分面检索：
        BM25 稀疏召回 + 256维余弦向量召回 -> RRF 融合 -> 业务与词组覆盖重排 -> 分面聚合。
        """
        f = filters or ProductSearchFilter()
        expanded = self.expand_query_synonyms(query) if enable_synonym_expansion else query.strip()
        q_vec = self.embedder.embed(expanded) if enable_vector else []

        bm25_ranked: list[tuple[dict[str, Any], float]] = []
        vec_ranked: list[tuple[dict[str, Any], float]] = []

        if self.es is not None:
            es_filters = self._build_es_filters(f)
            # 1. ES BM25 稀疏召回
            bm25_body = {
                "size": max(top_k * 4, 20),
                "query": {
                    "bool": {
                        "should": [
                            {
                                "multi_match": {
                                    "query": expanded,
                                    "fields": ["title^3", "tags^2.5", "brand^2", "description", "search_text"],
                                }
                            }
                        ]
                        if expanded
                        else [{"match_all": {}}],
                        "minimum_should_match": 1 if expanded else 0,
                        "filter": es_filters,
                    }
                },
            }
            resp_bm25 = self.es.search(index=self.index_name, body=bm25_body)
            for hit in resp_bm25["hits"]["hits"]:
                bm25_ranked.append((dict(hit["_source"]), float(hit["_score"] or 0.0)))

            # 2. ES 256 维 kNN 稠密向量召回
            if enable_vector and expanded:
                knn_body: dict[str, Any] = {
                    "size": max(top_k * 4, 20),
                    "knn": {
                        "field": "embedding",
                        "query_vector": q_vec,
                        "k": max(top_k * 4, 20),
                        "num_candidates": 60,
                        **({"filter": {"bool": {"filter": es_filters}}} if es_filters else {}),
                    },
                }
                resp_knn = self.es.search(index=self.index_name, body=knn_body)
                for hit in resp_knn["hits"]["hits"]:
                    vec_ranked.append((dict(hit["_source"]), float(hit["_score"] or 0.0)))
        else:
            with self._lock:
                # 1. 本地 BM25 稀疏召回
                if self._local_bm25 is not None and expanded:
                    q_tokens = tokenize_cn_en(expanded)
                    raw_scores = self._local_bm25.get_scores(q_tokens)
                    for pid, sc in zip(self._local_bm25_ids, raw_scores):
                        doc = self._local_docs[pid]
                        if sc > 0 and self._matches_filter(doc, f):
                            bm25_ranked.append((doc, float(sc)))
                    bm25_ranked.sort(key=lambda x: x[1], reverse=True)
                elif not expanded:
                    for doc in self._local_docs.values():
                        if self._matches_filter(doc, f):
                            bm25_ranked.append((doc, 1.0))

                # 2. 本地 256 维余弦向量召回
                if enable_vector and expanded:
                    qv = np.asarray(q_vec, dtype=np.float32)
                    for doc in self._local_docs.values():
                        if not self._matches_filter(doc, f):
                            continue
                        dv = np.asarray(doc["embedding"], dtype=np.float32)
                        sim = float(np.dot(qv, dv))
                        if sim > 0.05:
                            vec_ranked.append((doc, sim))
                    vec_ranked.sort(key=lambda x: x[1], reverse=True)

        # 3. 应用层 RRF 倒数排名融合
        rrf_k = 30
        merged: dict[int, dict[str, Any]] = {}
        for rank, (doc, sc) in enumerate(bm25_ranked, start=1):
            pid = int(doc["product_id"])
            entry = merged.setdefault(
                pid, {"doc": doc, "bm25": 0.0, "vec": 0.0, "rrf": 0.0}
            )
            entry["bm25"] = max(entry["bm25"], sc)
            entry["rrf"] += 1.0 / (rrf_k + rank)

        for rank, (doc, sc) in enumerate(vec_ranked, start=1):
            pid = int(doc["product_id"])
            entry = merged.setdefault(
                pid, {"doc": doc, "bm25": 0.0, "vec": 0.0, "rrf": 0.0}
            )
            entry["vec"] = max(entry["vec"], sc)
            entry["rrf"] += 1.15 / (rrf_k + rank)

        # 4. 业务与细粒度词组覆盖重排
        q_bigrams = {t for t in tokenize_cn_en(expanded) if len(t) >= 2}
        orig_bigrams = {t for t in tokenize_cn_en(query) if len(t) >= 2}
        max_rrf = max((m["rrf"] for m in merged.values()), default=1.0) or 1.0
        max_sales = max((int(m["doc"].get("sales_count", 1)) for m in merged.values()), default=1) or 1

        hits: list[ProductSearchHit] = []
        brand_facets: dict[str, int] = {}
        cat_facets: dict[str, int] = {}

        for entry in merged.values():
            doc = entry["doc"]
            brand_facets[doc["brand"]] = brand_facets.get(doc["brand"], 0) + 1
            cat_facets[doc["category"]] = cat_facets.get(doc["category"], 0) + 1

            if enable_business_rerank:
                title_tag_tokens = set(tokenize_cn_en(f"{doc['title']} {doc['brand']} {doc.get('tags', '')}"))
                all_tokens = title_tag_tokens | set(tokenize_cn_en(doc.get("description", "")))

                orig_cov = (
                    len(orig_bigrams & all_tokens) / max(1, len(orig_bigrams)) if orig_bigrams else 0.0
                )
                title_cov = (
                    len(q_bigrams & title_tag_tokens) / max(1, len(q_bigrams)) if q_bigrams else 0.0
                )
                norm_rrf = entry["rrf"] / max_rrf
                rating_norm = max(0.0, (float(doc["rating"]) - 4.0) / 1.0)
                sales_norm = math.log1p(int(doc["sales_count"])) / max(1e-6, math.log1p(max_sales))

                final_score = round(
                    0.38 * norm_rrf
                    + 0.26 * orig_cov
                    + 0.22 * title_cov
                    + 0.08 * rating_norm
                    + 0.06 * sales_norm,
                    4,
                )
            else:
                final_score = round(entry["bm25"] if not enable_vector else entry["rrf"], 4)

            hits.append(
                ProductSearchHit(
                    product_id=int(doc["product_id"]),
                    sku=doc["sku"],
                    title=doc["title"],
                    brand=doc["brand"],
                    category=doc["category"],
                    price_cents=int(doc["price_cents"]),
                    stock=int(doc["stock"]),
                    sales_count=int(doc["sales_count"]),
                    rating=float(doc["rating"]),
                    specs=doc.get("specs", {}),
                    tags=doc.get("tags", ""),
                    description=doc.get("description", ""),
                    bm25_score=round(entry["bm25"], 4),
                    vector_score=round(entry["vec"], 4),
                    final_score=final_score,
                )
            )

        if sort_by == "price_asc":
            hits.sort(key=lambda h: (h.price_cents, -h.final_score))
        elif sort_by == "price_desc":
            hits.sort(key=lambda h: (-h.price_cents, -h.final_score))
        elif sort_by == "sales_desc":
            hits.sort(key=lambda h: (-h.sales_count, -h.final_score))
        else:
            hits.sort(key=lambda h: h.final_score, reverse=True)

        return ProductSearchResponse(
            query=query,
            expanded_query=expanded,
            search_mode=self.search_mode,
            total_hits=len(hits),
            hits=hits[:top_k],
            facets={"brand": brand_facets, "category": cat_facets},
        )