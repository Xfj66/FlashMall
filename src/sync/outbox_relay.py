import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import redis
from sqlalchemy import select

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import OutboxEvent, Product
from src.search.hybrid_search import HybridProductSearchEngine, product_to_index_doc


@dataclass
class OutboxRelayMetrics:
    events_enqueued: int = 0
    events_published: int = 0
    cache_invalidations: int = 0
    retry_attempts: int = 0
    failed_dead_letters: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "events_enqueued": self.events_enqueued,
            "events_published": self.events_published,
            "cache_invalidations": self.cache_invalidations,
            "retry_attempts": self.retry_attempts,
            "failed_dead_letters": self.failed_dead_letters,
        }


class ProductDetailCache:
    """商品详情 Redis 缓存（带本地降级，由 Outbox Relay 在数据变更后自动失效）。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        prefer_local_fallback: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.redis, self.redis_mode = self._init_redis(prefer_fallback=prefer_local_fallback)
        self._lock = threading.RLock()
        self._local: dict[str, str] = {}

    def _init_redis(self, *, prefer_fallback: bool) -> tuple[redis.Redis | None, str]:
        if prefer_fallback:
            return None, "memory_fallback"
        try:
            client = redis.Redis.from_url(
                self.settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.5,
            )
            client.ping()
            return client, "redis_server"
        except Exception:
            return None, "memory_fallback"

    @staticmethod
    def _key(product_id: int) -> str:
        return f"flashmall:product:{product_id}"

    def get(self, product_id: int) -> dict[str, Any] | None:
        k = self._key(product_id)
        if self.redis is not None:
            raw = self.redis.get(k)
            return json.loads(raw) if raw else None
        with self._lock:
            raw = self._local.get(k)
            return json.loads(raw) if raw else None

    def set(self, product_id: int, data: dict[str, Any], ttl_sec: int = 300) -> None:
        k = self._key(product_id)
        raw = json.dumps(data, ensure_ascii=False)
        if self.redis is not None:
            self.redis.set(k, raw, ex=ttl_sec)
            return
        with self._lock:
            self._local[k] = raw

    def invalidate(self, product_id: int) -> None:
        k = self._key(product_id)
        if self.redis is not None:
            try:
                self.redis.delete(k)
            except Exception:
                pass
        with self._lock:
            self._local.pop(k, None)


class OutboxRelayWorker:
    """
    事务发件箱异步同步器（PostgreSQL Outbox -> Elasticsearch + Redis Cache Invalidation）：
    保障商品数据变更在数据库、搜索引擎与缓存之间达到最终一致性。
    """

    def __init__(
        self,
        db: DatabaseManager,
        search_engine: HybridProductSearchEngine,
        product_cache: ProductDetailCache,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.search = search_engine
        self.cache = product_cache
        self.settings = settings or get_settings()

        self.metrics = OutboxRelayMetrics()
        self._db_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def update_product_with_outbox(
        self,
        product_id: int,
        *,
        price_cents: int | None = None,
        stock: int | None = None,
        title: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any]:
        """
        在同一数据库事务内更新商品并写入 OutboxEvent，杜绝“写DB成功但发同步消息丢失”的双写不一致。
        """
        with self._db_lock:
            with self.db.get_session() as session:
                product = session.get(Product, product_id)
                if product is None:
                    raise ValueError(f"商品 {product_id} 不存在")

                if price_cents is not None:
                    product.price_cents = price_cents
                if stock is not None:
                    product.stock = stock
                if title is not None:
                    product.title = title
                if is_active is not None:
                    product.is_active = is_active
                product.version += 1
                session.flush()

                doc_payload = product_to_index_doc(product, self.search.embedder)
                # 载荷中剔除大向量数组，Relay 同步时按需重算以节省 Outbox 表存储空间
                compact_payload = {k: v for k, v in doc_payload.items() if k != "embedding"}
                ev_type = "PRODUCT_UPSERTED" if product.is_active else "PRODUCT_DELETED"

                event = OutboxEvent(
                    aggregate_type="product",
                    aggregate_id=str(product.id),
                    event_type=ev_type,
                    payload_json=json.dumps(compact_payload, ensure_ascii=False),
                    status="PENDING",
                )
                session.add(event)
                session.commit()
                self.metrics.events_enqueued += 1

                return {
                    "product_id": product.id,
                    "version": product.version,
                    "price_cents": product.price_cents,
                    "stock": product.stock,
                    "is_active": product.is_active,
                    "outbox_event_id": event.id,
                }

    def relay_once(
        self,
        *,
        batch_size: int = 50,
        simulate_es_failure: bool = False,
    ) -> int:
        """
        拉取一批 PENDING 发件箱事件并同步至 Elasticsearch + 失效 Redis 缓存。
        返回本轮成功发布（PUBLISHED）的事件条数。
        """
        with self._db_lock:
            with self.db.get_session() as session:
                events = session.scalars(
                    select(OutboxEvent)
                    .where(OutboxEvent.status == "PENDING")
                    .order_by(OutboxEvent.id.asc())
                    .limit(batch_size)
                ).all()

        published = 0
        for ev in events:
            payload = json.loads(ev.payload_json)
            pid = int(ev.aggregate_id)
            try:
                if simulate_es_failure:
                    raise RuntimeError("simulated Elasticsearch timeout")

                if ev.event_type == "PRODUCT_DELETED":
                    self.search.delete_document(pid, refresh=True)
                else:
                    self.search.upsert_document(payload, refresh=True)

                # 同步失效商品详情缓存，防止旧价残留
                self.cache.invalidate(pid)
                self.metrics.cache_invalidations += 1

                with self._db_lock:
                    with self.db.get_session() as session:
                        row = session.get(OutboxEvent, ev.id)
                        if row is not None:
                            row.status = "PUBLISHED"
                            row.published_at = datetime.now(timezone.utc)
                            session.commit()
                self.metrics.events_published += 1
                published += 1
            except Exception as exc:
                self.metrics.retry_attempts += 1
                with self._db_lock:
                    with self.db.get_session() as session:
                        row = session.get(OutboxEvent, ev.id)
                        if row is not None:
                            row.retry_count += 1
                            row.last_error = str(exc)[:300]
                            if row.retry_count >= self.settings.outbox_max_retries:
                                row.status = "FAILED"
                                self.metrics.failed_dead_letters += 1
                            session.commit()
        return published

    def drain_pending(self, *, batch_size: int = 100) -> int:
        total = 0
        while True:
            n = self.relay_once(batch_size=batch_size)
            total += n
            if n == 0:
                break
        return total

    def start_background(self, poll_interval_sec: float = 0.2) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                n = self.relay_once(batch_size=50)
                if n == 0:
                    time.sleep(poll_interval_sec)

        self._thread = threading.Thread(target=_loop, name="flashmall-outbox-relay", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)