from fastapi.testclient import TestClient

from src.agent.shopping_agent import FlashMallShoppingAgent
from src.api.app import create_app
from src.db.database import DatabaseManager
from src.search.hybrid_search import HybridProductSearchEngine
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutService
from src.trade.promotion_engine import PromotionEngine


def _setup_mcp_agent():
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_catalog_and_coupons()
    search = HybridProductSearchEngine(prefer_local_fallback=True)
    search.sync_all_from_db(db)
    promo = PromotionEngine(db)
    cart = CartService(db, promo)
    checkout = CheckoutService(db, promo, prefer_local_fallback=True)
    agent = FlashMallShoppingAgent(db, search, promo, cart, checkout)
    return agent


def test_mcp_protocol_tools_and_progressive_resources():
    """验证标准 MCP JSON-RPC 2.0 工具发现、紧凑卡片检索与按需 Resource 完整披露。"""
    agent = _setup_mcp_agent()
    tools = agent.mcp.list_tools()
    assert len(tools) == 5
    assert {t["name"] for t in tools} >= {"search_products", "quote_promotion", "prepare_checkout_preview"}

    search_out = agent.mcp.call_tool("search_products", {"query": "3000以内轻薄本", "category": "laptop", "max_price_cents": 300000})
    card = search_out["hits"][0]
    assert card["sku"] == "FM-LAP-003"
    assert "description" not in card  # 渐进式裁剪：检索卡片不含长描述
    assert card["detail_resource_uri"] == "flashmall://products/FM-LAP-003"

    # 按 URI 读取完整商品详情资源
    full_detail = agent.mcp.read_resource(card["detail_resource_uri"])
    assert full_detail["sku"] == "FM-LAP-003"
    assert len(full_detail["description"]) > 10


def test_category_disambiguation_fixes_powerbank_for_laptop():
    """验证句末中心语与介词降权修复“给笔记本快充的充电宝”被误判为笔记本的缺陷。"""
    agent = _setup_mcp_agent()
    res = agent.chat(
        user_id="u_disambig",
        session_id="s_disambig",
        message="能给笔记本快充且可上飞机的充电宝",
    )
    assert res.slots.category == "accessory"
    assert res.recommended_products[0]["sku"] == "FM-ACC-001"
    assert "tools/call:search_products" in res.mcp_calls_used


def test_context_manager_enforces_budget_and_isolates_categories():
    """验证多轮对话中 ContextManager 严格控预算、压降 Token 并在切换品类时隔离旧上下文。"""
    agent = _setup_mcp_agent()
    sid = "s_ctx_iso"

    agent.chat(user_id="u_ctx", session_id=sid, message="推荐适合写代码的轻薄本")
    agent.chat(user_id="u_ctx", session_id=sid, message="预算控制在3500以内")
    agent.chat(user_id="u_ctx", session_id=sid, message="对比前两款")
    r_switch = agent.chat(user_id="u_ctx", session_id=sid, message="换个品类，推荐500以内降噪耳机")

    snap = r_switch.context_snapshot
    assert snap["budget_compliant"] is True
    assert snap["managed_tokens"] <= snap["budget_tokens"]
    assert "laptop" in snap["isolated_categories"]
    assert snap["active_window_categories"] == []  # 刚切换完成隔离，活跃窗口不含旧品类残留
    assert agent.context_manager.metrics.token_reduction_pct > 20.0


def test_fastapi_exposes_standard_mcp_json_rpc_endpoint():
    """验证 FastAPI 暴露 /mcp/rpc JSON-RPC 2.0 端点与完整 MCP/Context 监控指标。"""
    app = create_app(prefer_local_infra=True, start_background_workers=False)
    with TestClient(app) as client:
        rpc_list = client.post(
            "/mcp/rpc",
            json={"jsonrpc": "2.0", "id": "1", "method": "tools/list"},
        )
        assert rpc_list.status_code == 200
        assert len(rpc_list.json()["result"]["tools"]) == 5

        rpc_res = client.post(
            "/mcp/rpc",
            json={"jsonrpc": "2.0", "id": "2", "method": "resources/read", "params": {"uri": "flashmall://catalog/summary"}},
        )
        assert rpc_res.status_code == 200
        assert "30" in rpc_res.json()["result"]["contents"][0]["text"]

        metrics = client.get("/api/v1/metrics").json()
        assert "mcp_protocol" in metrics and "context_engineering" in metrics