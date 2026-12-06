from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import func, select, update

from src.db.database import DatabaseManager
from src.db.models import Order, Product
from src.search.hybrid_search import HybridProductSearchEngine
from src.sync.outbox_relay import OutboxRelayWorker, ProductDetailCache
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutRequestItem, CheckoutService
from src.trade.promotion_engine import CartLineItem, PromotionEngine


def _setup_stage2():
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_catalog_and_coupons()
    promo = PromotionEngine(db)
    cart = CartService(db, promo)
    checkout = CheckoutService(db, promo, prefer_local_fallback=True)
    return db, promo, cart, checkout


def test_promotion_engine_solves_stacking_vs_exclusive_and_addons():
    """验证同组互斥、跨组叠加、排他券比选与凑单反向省钱。"""
    _, promo, _, _ = _setup_stage2()

    # 1. 2899元笔记本：笔记本200 + 平台120 = 320元，实付 2579元
    laptop = [CartLineItem(product_id=3, title="MagicBook X14", category="laptop", unit_price_cents=289900, quantity=1)]
    q1 = promo.calculate_best_quote(laptop)
    assert q1.discount_cents == 32000
    assert q1.payable_cents == 257900
    assert {c.code for c in q1.applied_coupons} == {"CAT_LAPTOP_200", "PLAT_1000_120"}

    # 2. 智能凑单：加购 129元充电头触达 3000-350 门槛，实付从 2579 降至 2478（净省 101 元！）
    addons = promo.suggest_add_ons(laptop)
    assert len(addons) >= 1
    best_addon = addons[0]
    assert best_addon.target_coupon_code == "PLAT_3000_350"
    assert best_addon.net_extra_cost_cents < 0
    assert best_addon.new_payable_cents < q1.payable_cents

    # 3. 4499元手机：排他 VIP 92折 (359.92元) 优于 平台满3000减350 (350元)
    phone = [CartLineItem(product_id=7, title="小米15", category="phone", unit_price_cents=449900, quantity=1)]
    q2 = promo.calculate_best_quote(phone)
    assert q2.discount_cents == 35992
    assert [c.code for c in q2.applied_coupons] == ["VIP_92_OFF"]


def test_cart_checkout_clears_cart_and_syncs_stock_via_outbox():
    """验证购物车结算后自动清空购物车，并通过同事务 Outbox 同步扣减后的库存至搜索引擎。"""
    db, promo, cart, checkout = _setup_stage2()
    search = HybridProductSearchEngine(prefer_local_fallback=True)
    search.sync_all_from_db(db)
    cache = ProductDetailCache(prefer_local_fallback=True)
    relay = OutboxRelayWorker(db, search, cache)

    # 预写旧缓存
    cache.set(3, {"product_id": 3, "stock": 60})

    summary = cart.add_item("u_cart", product_id=3, quantity=1)
    summary = cart.add_item("u_cart", product_id=26, quantity=1)
    assert summary.quote.discount_cents == 55000
    assert summary.quote.payable_cents == 247800

    token = checkout.issue_idempotency_token("u_cart")
    res = checkout.checkout(user_id="u_cart", idempotency_key=token, clear_user_cart=True)
    assert res.success is True
    assert res.payable_cents == 247800

    # 购物车应已清空
    after_cart = cart.get_cart_summary("u_cart")
    assert len(after_cart.items) == 0

    # 排空 Outbox 后，搜索引擎库存与销量同步更新、旧缓存失效
    assert relay.drain_pending() == 2
    assert search.get_indexed_document(3)["stock"] == 59
    assert search.get_indexed_document(26)["stock"] == 199
    assert cache.get(3) is None


def test_100_concurrent_duplicate_submissions_create_only_one_order():
    """验证 100 并发相同幂等键提交只建 1 单、只扣 1 次库存，且清除 Redis 缓存后 DB 唯一键依然兜底防重。"""
    db, _, _, checkout = _setup_stage2()
    token = "IDEM-CONCURRENT-TEST-001"

    with ThreadPoolExecutor(max_workers=100) as pool:
        results = list(
            pool.map(
                lambda _: checkout.checkout(
                    user_id="u_dup",
                    idempotency_key=token,
                    items=[CheckoutRequestItem(product_id=1, quantity=2)],
                ),
                range(100),
            )
        )

    assert all(r.success for r in results)
    assert len({r.order_id for r in results}) == 1
    assert sum(1 for r in results if not r.replayed) == 1
    assert sum(1 for r in results if r.replayed) == 99

    # 模拟 Redis 幂等键意外丢失，再次以同一令牌提交 -> DB 唯一约束兜底返回原订单
    checkout._release_idem_slot(token)
    again = checkout.checkout(
        user_id="u_dup",
        idempotency_key=token,
        items=[CheckoutRequestItem(product_id=1, quantity=2)],
    )
    assert again.success is True and again.replayed is True
    assert again.order_id == results[0].order_id

    with db.get_session() as session:
        assert session.scalar(select(func.count(Order.id)).where(Order.idempotency_key == token)) == 1
        assert session.get(Product, 1).stock == 38  # 初始 40 - 2 = 38


def test_optimistic_lock_retries_and_succeeds_on_version_conflict():
    """验证扣减前遭遇其他事务修改 version 导致 CAS 失败时，乐观锁自动重试并最终扣减成功。"""
    db, _, _, checkout = _setup_stage2()
    injected = {"done": False}

    def _simulate_concurrent_bump(product_id: int, attempt: int):
        # 仅在第 1 次尝试时外部递增 version，制造乐观锁冲突
        if attempt == 1 and not injected["done"]:
            injected["done"] = True
            with db.get_session() as s2:
                s2.execute(
                    update(Product).where(Product.id == product_id).values(version=Product.version + 1)
                )
                s2.commit()

    res = checkout.checkout(
        user_id="u_opt",
        idempotency_key="IDEM-OPT-RETRY-01",
        items=[CheckoutRequestItem(product_id=2, quantity=1)],
        before_optimistic_update_hook=_simulate_concurrent_bump,
    )
    assert res.success is True
    assert checkout.metrics.optimistic_lock_retries == 1
    with db.get_session() as session:
        p2 = session.get(Product, 2)
        assert p2.stock == 54  # 55 - 1
        assert p2.version == 3  # 1 -> 冲突+1 -> 重试成功+1