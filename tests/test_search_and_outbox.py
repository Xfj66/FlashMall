from sqlalchemy import select

from src.db.database import DatabaseManager
from src.db.models import OutboxEvent
from src.search.hybrid_search import HybridProductSearchEngine, ProductSearchFilter
from src.sync.outbox_relay import OutboxRelayWorker, ProductDetailCache


def _setup_stage1():
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_catalog_and_coupons()
    search = HybridProductSearchEngine(prefer_local_fallback=True)
    search.sync_all_from_db(db)
    cache = ProductDetailCache(prefer_local_fallback=True)
    relay = OutboxRelayWorker(db, search, cache)
    return db, search, cache, relay


def test_hybrid_faceted_search_and_synonym_expansion():
    """验证电商口语同义词扩展、多维分面过滤与准确排序。"""
    _, search, _, _ = _setup_stage1()

    # 1. 口语查询 + 价格区间与类目分面过滤
    resp = search.search(
        "3000以内适合敲代码续航强的轻薄本",
        filters=ProductSearchFilter(category="laptop", max_price_cents=300000),
        top_k=5,
    )
    assert resp.total_hits >= 1
    assert resp.hits[0].sku == "FM-LAP-003"
    assert all(h.price_cents <= 300000 and h.category == "laptop" for h in resp.hits)
    assert "荣耀" in resp.facets["brand"]

    # 2. 按价格升序排序验证
    asc_resp = search.search(
        "机械键盘",
        filters=ProductSearchFilter(category="keyboard"),
        top_k=4,
        sort_by="price_asc",
    )
    prices = [h.price_cents for h in asc_resp.hits]
    assert prices == sorted(prices)


def test_outbox_atomic_price_update_syncs_es_and_invalidates_cache():
    """验证 DB 改价与 Outbox 原子提交，Relay 后搜索引擎更新为新价且 Redis 缓存失效。"""
    db, search, cache, relay = _setup_stage1()

    # 预先写入旧价缓存
    cache.set(1, {"product_id": 1, "price_cents": 529900})
    assert cache.get(1)["price_cents"] == 529900

    # 执行改价（同一事务写入 Outbox）
    mut = relay.update_product_with_outbox(1, price_cents=479900, stock=25)
    assert mut["version"] == 2

    # Relay 执行前：搜索引擎仍是旧价，Outbox 存在 1 条 PENDING
    assert search.get_indexed_document(1)["price_cents"] == 529900

    # 执行 Relay 同步
    published = relay.relay_once()
    assert published == 1
    assert search.get_indexed_document(1)["price_cents"] == 479900
    assert search.get_indexed_document(1)["stock"] == 25
    assert cache.get(1) is None  # 旧缓存已失效

    with db.get_session() as session:
        ev = session.get(OutboxEvent, mut["outbox_event_id"])
        assert ev is not None and ev.status == "PUBLISHED"


def test_outbox_handles_product_deactivation_and_retry_dlq():
    """验证商品下架从搜索索引剔除，以及 ES 连续失败触发重试与 FAILED 死信隔离。"""
    db, search, _cache, relay = _setup_stage1()

    # 1. 商品下架同步剔除索引
    relay.update_product_with_outbox(2, is_active=False)
    assert relay.relay_once() == 1
    assert search.get_indexed_document(2) is None

    # 2. 模拟 ES 连续宕机 3 次 -> 自动标记 FAILED 死信不再无限重试
    mut = relay.update_product_with_outbox(3, price_cents=269900)
    for _ in range(3):
        assert relay.relay_once(simulate_es_failure=True) == 0

    assert relay.metrics.failed_dead_letters == 1
    with db.get_session() as session:
        ev = session.scalar(select(OutboxEvent).where(OutboxEvent.id == mut["outbox_event_id"]))
        assert ev is not None and ev.status == "FAILED" and ev.retry_count == 3