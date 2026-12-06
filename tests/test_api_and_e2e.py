from fastapi.testclient import TestClient

from src.api.app import create_app


def test_flashmall_end_to_end_via_fastapi():
    """验证混合检索 -> 缓存读取 -> Outbox改价同步 -> 购物车凑单 -> 防重结算 -> 多轮导购HITL全链路。"""
    app = create_app(prefer_local_infra=True, start_background_workers=False)

    with TestClient(app) as client:
        # 1. 健康探活
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. 混合分面检索
        sr = client.post(
            "/api/v1/products/search",
            json={"query": "3000以内写代码轻薄本", "category": "laptop", "max_price_cents": 300000},
        )
        assert sr.status_code == 200
        assert sr.json()["hits"][0]["sku"] == "FM-LAP-003"

        # 3. 商品详情缓存命中 + Outbox 改价同步失效旧缓存
        d1 = client.get("/api/v1/products/3").json()
        d2 = client.get("/api/v1/products/3").json()
        assert d1["cache_hit"] is False and d2["cache_hit"] is True

        upd = client.patch(
            "/api/v1/admin/products/3",
            json={"price_cents": 289900, "stock": 55},
            params={"sync_immediately": True},
        )
        assert upd.status_code == 200 and upd.json()["version"] == 2
        d3 = client.get("/api/v1/products/3").json()
        assert d3["cache_hit"] is False and d3["stock"] == 55

        # 4. 购物车加购 + 幂等防重结算（同一令牌连发两次仅建 1 单）
        client.post("/api/v1/cart/items", json={"user_id": "api_u1", "product_id": 3, "quantity": 1})
        client.post("/api/v1/cart/items", json={"user_id": "api_u1", "product_id": 26, "quantity": 1})
        cart = client.get("/api/v1/cart/api_u1").json()
        assert cart["quote"]["payable_cents"] == 247800

        tok = client.post("/api/v1/checkout/token", params={"user_id": "api_u1"}).json()["idempotency_key"]
        ck1 = client.post("/api/v1/checkout", json={"user_id": "api_u1", "idempotency_key": tok}).json()
        ck2 = client.post("/api/v1/checkout", json={"user_id": "api_u1", "idempotency_key": tok}).json()
        assert ck1["success"] is True and ck1["replayed"] is False
        assert ck2["success"] is True and ck2["replayed"] is True
        assert ck1["order_id"] == ck2["order_id"]

        # 5. 多轮导购 + HITL 人工确认下单端点
        c1 = client.post(
            "/api/v1/agent/chat",
            json={"user_id": "api_u2", "session_id": "s_e2e", "message": "直接帮我下单买小米 15"},
        ).json()
        assert c1["awaiting_confirmation"] is True
        assert c1["pending_approval"]["payable_cents"] == 413908

        c2 = client.post(
            "/api/v1/agent/confirm",
            json={"session_id": "s_e2e", "approved": True},
        ).json()
        assert c2["awaiting_confirmation"] is False
        assert c2["checkout_result"]["success"] is True

        # 6. 触发 Outbox 同步并校验全局监控指标
        rel = client.post("/api/v1/admin/outbox/relay").json()
        assert rel["published"] >= 1

        orders = client.get("/api/v1/orders").json()
        assert len(orders) == 2

        m = client.get("/api/v1/metrics").json()
        assert m["checkout"]["orders_created"] == 2
        assert m["checkout"]["idempotent_replays"] == 1
        assert m["shopping_agent"]["hitl_approved"] == 1