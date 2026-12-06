from sqlalchemy import func, select

from src.agent.loop_guard import ToolLoopGuard
from src.agent.shopping_agent import FlashMallShoppingAgent
from src.db.database import DatabaseManager
from src.db.models import Order, Product
from src.search.hybrid_search import HybridProductSearchEngine
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutService
from src.trade.promotion_engine import PromotionEngine


def _setup_stage3():
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_catalog_and_coupons()
    search = HybridProductSearchEngine(prefer_local_fallback=True)
    search.sync_all_from_db(db)
    promo = PromotionEngine(db)
    cart = CartService(db, promo)
    checkout = CheckoutService(db, promo, prefer_local_fallback=True)
    agent = FlashMallShoppingAgent(db, search, promo, cart, checkout)
    return db, agent, cart


def test_multi_turn_slot_inheritance_and_category_switch_reset():
    """验证多轮选品槽位累加继承，以及切换品类时自动清空旧预算与旧品类约束。"""
    _, agent, _ = _setup_stage3()
    sid = "sess_multi_01"

    # Turn 1: 宽泛需求 -> 记住 laptop 品类
    r1 = agent.chat(user_id="u1", session_id=sid, message="推荐适合写代码的轻薄本")
    assert r1.slots.category == "laptop"
    assert len(r1.recommended_products) >= 2

    # Turn 2: 仅补充预算与续航 -> 自动继承 laptop 并精准命中 2899 元 MagicBook X14
    r2 = agent.chat(user_id="u1", session_id=sid, message="预算控制在3000以内，续航要强")
    assert r2.slots.category == "laptop"
    assert r2.slots.max_price_cents == 300000
    assert r2.recommended_products[0]["sku"] == "FM-LAP-003"

    # Turn 3: 切换品类到耳机 -> 自动重置旧预算与旧品类
    r3 = agent.chat(user_id="u1", session_id=sid, message="顺便看看500以内在图书馆隔音好的降噪耳机")
    assert r3.slots.category == "audio"
    assert r3.slots.max_price_cents == 50000
    assert all(p["category"] == "audio" and p["price_cents"] <= 50000 for p in r3.recommended_products)


def test_contextual_comparison_and_add_to_cart_with_addon_savings():
    """验证“对比前两款”指代比价，以及加购 2899 笔记本自动提示凑单反向省钱。"""
    _, agent, _ = _setup_stage3()
    sid = "sess_cmp_01"

    agent.chat(user_id="u2", session_id=sid, message="推荐3500以内的写代码轻薄本")
    cmp_resp = agent.chat(user_id="u2", session_id=sid, message="对比一下前两款哪个更划算")
    assert cmp_resp.intent == "compare_products"
    assert len(cmp_resp.compared_products) == 2
    assert "| 商品型号 |" in cmp_resp.reply

    # 指定型号加购并查看凑单建议
    add_resp = agent.chat(
        user_id="u2",
        session_id=sid,
        message="帮我把荣耀 MagicBook X14 加入购物车，顺便看看怎么凑单最划算",
    )
    assert add_resp.intent == "add_to_cart"
    assert "净省" in add_resp.reply
    assert "3000" in add_resp.reply


def test_hitl_order_confirmation_gate_prevents_unauthorized_checkout():
    """验证 LangGraph interrupt_before 人工确认门控：下单前必须挂起确认，拒绝零扣款，确认才建单。"""
    db, agent, _ = _setup_stage3()
    sid = "sess_hitl_01"

    with db.get_session() as session:
        stock_before = session.get(Product, 3).stock

    # 1. 发起直接下单 -> 必须在 execute_checkout 前挂起，DB 订单数仍为 0
    r_pause = agent.chat(user_id="u_hitl", session_id=sid, message="直接帮我下单买荣耀 MagicBook X14")
    assert r_pause.awaiting_confirmation is True
    assert r_pause.pending_approval is not None
    assert r_pause.pending_approval.payable_cents == 257900
    assert r_pause.checkout_result is None

    with db.get_session() as session:
        assert session.scalar(select(func.count(Order.id))) == 0
        assert session.get(Product, 3).stock == stock_before

    # 2. 用户回复“取消” -> 安全退出，依然 0 订单
    r_cancel = agent.chat(user_id="u_hitl", session_id=sid, message="取消")
    assert r_cancel.awaiting_confirmation is False
    assert r_cancel.checkout_result is None
    assert agent.metrics.hitl_rejected == 1

    # 3. 再次发起下单并回复“确认下单” -> 从断点恢复并真实扣库存建单
    r_pause_2 = agent.chat(user_id="u_hitl", session_id=sid, message="还是帮我下单买荣耀 MagicBook X14")
    assert r_pause_2.awaiting_confirmation is True

    r_ok = agent.chat(user_id="u_hitl", session_id=sid, message="确认下单")
    assert r_ok.awaiting_confirmation is False
    assert r_ok.checkout_result is not None
    assert r_ok.checkout_result["success"] is True
    assert r_ok.checkout_result["order_id"].startswith("FM-")
    assert agent.metrics.hitl_approved == 1

    with db.get_session() as session:
        assert session.scalar(select(func.count(Order.id))) == 1
        assert session.get(Product, 3).stock == stock_before - 1


def test_loop_guard_blocks_duplicate_calls_and_breaks_circuit():
    """验证 LoopGuard 拦截相同参数重复调用，并在超出单轮调用预算时触发熔断。"""
    guard = ToolLoopGuard(max_calls_per_turn=3, max_identical_executions=1)
    guard.reset_turn("t1")

    counter = {"runs": 0}

    def _work():
        counter["runs"] += 1
        return f"result_{counter['runs']}"

    # 首次执行放行
    c1 = guard.execute("t1", "hybrid_search", {"q": "轻薄本"}, _work)
    assert c1.allowed is True and c1.value == "result_1"

    # 相同参数再次调用被拦截并返回缓存值，不重复执行底层函数
    c2 = guard.execute("t1", "hybrid_search", {"q": "轻薄本"}, _work)
    assert c2.allowed is False and c2.reason == "DUPLICATE_CALL_BLOCKED" and c2.from_cache is True
    assert counter["runs"] == 1

    # 再执行 2 次不同工具调用（累计达到 max_calls_per_turn=3）
    assert guard.execute("t1", "quote", {"id": 1}, _work).allowed is True
    assert guard.execute("t1", "quote", {"id": 2}, _work).allowed is True

    # 第 4 次新调用触发熔断
    c_break = guard.execute("t1", "quote", {"id": 3}, _work)
    assert c_break.allowed is False and c_break.reason == "CIRCUIT_BREAK_MAX_CALLS"
    assert guard.metrics.blocked_duplicate_calls == 1
    assert guard.metrics.circuit_breaks == 1