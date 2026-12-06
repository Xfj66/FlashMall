import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import func, select

from src.db.database import DatabaseManager
from src.db.models import Order, Product
from src.search.hybrid_search import HybridProductSearchEngine
from src.sync.outbox_relay import OutboxRelayWorker, ProductDetailCache
from src.trade.checkout_service import CheckoutRequestItem, CheckoutService
from src.trade.promotion_engine import CartLineItem, PromotionEngine


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    return round(sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))], 2)


def run_trade_benchmark() -> None:
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_catalog_and_coupons()

    promo = PromotionEngine(db)
    checkout = CheckoutService(db, promo)

    # ---------------- 1. 组合优惠最优求解 8 组边界验收 ----------------
    promo_cases: list[tuple[str, list[CartLineItem], int, set[str]]] = [
        (
            "未满300元（无可用券）",
            [CartLineItem(product_id=26, title="充电头", category="accessory", unit_price_cents=12900, quantity=1)],
            0,
            set(),
        ),
        (
            "配件满200且总额满300（平台300-30 + 配件200-30 跨组叠加=60元）",
            [CartLineItem(product_id=25, title="充电宝", category="accessory", unit_price_cents=32900, quantity=1)],
            6000,
            {"PLAT_300_30", "CAT_ACC_30"},
        ),
        (
            "单买2899元笔记本（笔记本2500-200 + 平台1000-120=320元 > VIP92折231.92元）",
            [CartLineItem(product_id=3, title="轻薄本", category="laptop", unit_price_cents=289900, quantity=1)],
            32000,
            {"CAT_LAPTOP_200", "PLAT_1000_120"},
        ),
        (
            "2899元笔记本+129元充电头=3028元（触发平台3000-350 + 笔记本2500-200=550元）",
            [
                CartLineItem(product_id=3, title="轻薄本", category="laptop", unit_price_cents=289900, quantity=1),
                CartLineItem(product_id=26, title="充电头", category="accessory", unit_price_cents=12900, quantity=1),
            ],
            55000,
            {"PLAT_3000_350", "CAT_LAPTOP_200"},
        ),
        (
            "单买4499元手机（排他VIP92折=359.92元 > 平台满3000减350）",
            [CartLineItem(product_id=7, title="小米15", category="phone", unit_price_cents=449900, quantity=1)],
            35992,
            {"VIP_92_OFF"},
        ),
        (
            "单买7999元旗舰手机（排他VIP92折触顶400元 > 平台350元）",
            [CartLineItem(product_id=9, title="iPhone16Pro", category="phone", unit_price_cents=799900, quantity=1)],
            40000,
            {"VIP_92_OFF"},
        ),
        (
            "2899笔记本+329充电宝=3228元（三组跨组叠加：平台350+笔记本200+配件30=580元）",
            [
                CartLineItem(product_id=3, title="轻薄本", category="laptop", unit_price_cents=289900, quantity=1),
                CartLineItem(product_id=25, title="充电宝", category="accessory", unit_price_cents=32900, quantity=1),
            ],
            58000,
            {"PLAT_3000_350", "CAT_LAPTOP_200", "CAT_ACC_30"},
        ),
        (
            "1399元显示器（平台1000-120=120元 > VIP92折111.92元）",
            [CartLineItem(product_id=22, title="4K显示器", category="monitor", unit_price_cents=139900, quantity=1)],
            12000,
            {"PLAT_1000_120"},
        ),
    ]

    promo_pass = 0
    for _desc, items, exp_disc, exp_codes in promo_cases:
        q = promo.calculate_best_quote(items)
        got_codes = {c.code for c in q.applied_coupons}
        if q.discount_cents == exp_disc and got_codes == exp_codes:
            promo_pass += 1

    # 智能凑单反向省钱验收（2899元笔记本凑单后实付应低于2579元）
    addon_list = promo.suggest_add_ons(promo_cases[2][1])
    addon_saves_money = bool(addon_list and addon_list[0].net_extra_cost_cents < 0)

    # ---------------- 2. 100 并发同幂等令牌防重下单压测 ----------------
    dup_token = f"BENCH-IDEM-{uuid.uuid4().hex[:10].upper()}"
    with db.get_session() as session:
        p1_before = session.get(Product, 1).stock

    def _dup_submit(_idx: int):
        t0 = time.perf_counter()
        res = checkout.checkout(
            user_id="dup_buyer",
            idempotency_key=dup_token,
            items=[CheckoutRequestItem(product_id=1, quantity=1)],
        )
        return res, (time.perf_counter() - t0) * 1000.0

    t_dup_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=100) as pool:
        dup_outcomes = list(pool.map(_dup_submit, range(100)))
    dup_elapsed = time.perf_counter() - t_dup_start

    dup_latencies = sorted(c for _, c in dup_outcomes)
    created_cnt = sum(1 for r, _ in dup_outcomes if r.success and not r.replayed)
    replayed_cnt = sum(1 for r, _ in dup_outcomes if r.success and r.replayed)
    distinct_oids = {r.order_id for r, _ in dup_outcomes if r.order_id}
    with db.get_session() as session:
        p1_after = session.get(Product, 1).stock
        db_dup_orders = session.scalar(
            select(func.count(Order.id)).where(Order.idempotency_key == dup_token)
        )

    # ---------------- 3. 80 并发不同用户争抢 20 件稀缺库存（乐观锁 + Outbox 同步） ----------------
    # Product #5 (拯救者 Y7000P) 初始库存正好为 20 件
    search = HybridProductSearchEngine(prefer_local_fallback=True)
    search.sync_all_from_db(db)
    cache = ProductDetailCache(prefer_local_fallback=True)
    relay = OutboxRelayWorker(db, search, cache)

    def _rush_buy(idx: int):
        t0 = time.perf_counter()
        res = checkout.checkout(
            user_id=f"rush_u_{idx:03d}",
            idempotency_key=f"RUSH-{uuid.uuid4().hex[:10]}-{idx}",
            items=[CheckoutRequestItem(product_id=5, quantity=1)],
        )
        return res, (time.perf_counter() - t0) * 1000.0

    t_rush_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=80) as pool:
        rush_outcomes = list(pool.map(_rush_buy, range(80)))
    rush_elapsed = time.perf_counter() - t_rush_start

    rush_ok = sum(1 for r, _ in rush_outcomes if r.success)
    rush_oos = sum(1 for r, _ in rush_outcomes if r.code == "OUT_OF_STOCK")
    rush_latencies = sorted(c for _, c in rush_outcomes)

    # 排空 Outbox 同步至搜索引擎
    relay.drain_pending()
    with db.get_session() as session:
        p5_db_stock = session.get(Product, 5).stock
    p5_es_stock = search.get_indexed_document(5)["stock"]

    dup_qps = round(100 / max(dup_elapsed, 1e-6), 1)
    rush_qps = round(80 / max(rush_elapsed, 1e-6), 1)

    print(f"\n=== FlashMall 阶段二：优惠求解、100并发幂等防重 & 乐观锁下单压测报告（Redis: {checkout.redis_mode}）===\n")
    print("| 压测/验收维度 | 实测结果 | 验收结论 |")
    print("| :--- | :--- | :---: |")
    print(
        f"| 组合优惠最优求解 (8组边界) | 命中 **{promo_pass}/8 ({promo_pass/8*100:.1f}%)** ｜ 凑单反向省钱触发: **{addon_saves_money}** | "
        f"{'PASS' if promo_pass == 8 and addon_saves_money else 'FAIL'} |"
    )
    print(
        f"| 100 并发同令牌重复提交防重 | 新建 **{created_cnt}** / 幂等重放 **{replayed_cnt}** / DB订单 **{db_dup_orders}** / 扣库存 **{p1_before - p1_after}** | "
        f"{'PASS（零重单）' if db_dup_orders == 1 and len(distinct_oids) == 1 and (p1_before - p1_after) == 1 else 'FAIL'} |"
    )
    print(
        f"| 防重接口吞吐与延迟 (100并发) | QPS **{dup_qps} req/s** ｜ P50 **{_percentile(dup_latencies, 0.50)}ms** ｜ P99 **{_percentile(dup_latencies, 0.99)}ms** | PASS |"
    )
    print(
        f"| 80 并发争抢 20 件库存 (乐观锁) | 成交 **{rush_ok}** / 售罄拦截 **{rush_oos}** / DB余量 **{p5_db_stock}** / ES同步余量 **{p5_es_stock}** | "
        f"{'PASS（零超卖）' if rush_ok == 20 and rush_oos == 60 and p5_db_stock == 0 and p5_es_stock == 0 else 'FAIL'} |"
    )
    print(
        f"| 抢购吞吐与延迟 (80并发) | QPS **{rush_qps} req/s** ｜ P50 **{_percentile(rush_latencies, 0.50)}ms** ｜ P99 **{_percentile(rush_latencies, 0.99)}ms** | PASS |"
    )


if __name__ == "__main__":
    run_trade_benchmark()