import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from sqlalchemy import select

from src.agent.context_manager import ShoppingContextManager
from src.agent.shopping_agent import FlashMallShoppingAgent
from src.api.schemas import (
    AgentChatRequest,
    AgentConfirmRequest,
    CartAddRequest,
    CartUpdateRequest,
    CheckoutPayload,
    ProductSearchRequest,
    ProductUpdateRequest,
)
from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Order, OrderItem, OutboxEvent, Product
from src.mcp.protocol import FlashMallMCPClient, FlashMallMCPServer
from src.search.hybrid_search import HybridProductSearchEngine, ProductSearchFilter
from src.sync.outbox_relay import OutboxRelayWorker, ProductDetailCache
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutRequestItem, CheckoutService
from src.trade.promotion_engine import PromotionEngine


class FlashMallContainer:
    """集中持有 FlashMall 全链路引擎（检索、交易、MCP 协议层、Context 治理与导购 Agent）。"""

    def __init__(
        self,
        settings: Settings,
        *,
        prefer_local_infra: bool = False,
        start_background_workers: bool = True,
    ) -> None:
        self.settings = settings
        self.db = DatabaseManager(settings, prefer_sqlite_memory=prefer_local_infra)
        self.product_count, self.coupon_count = self.db.seed_catalog_and_coupons()

        self.search = HybridProductSearchEngine(
            settings, prefer_local_fallback=prefer_local_infra
        )
        self.search.sync_all_from_db(self.db)

        self.product_cache = ProductDetailCache(
            settings, prefer_local_fallback=prefer_local_infra
        )
        self.relay = OutboxRelayWorker(
            self.db, self.search, self.product_cache, settings
        )

        self.promo = PromotionEngine(self.db)
        self.cart = CartService(self.db, self.promo)
        self.checkout = CheckoutService(
            self.db,
            self.promo,
            settings,
            prefer_local_fallback=prefer_local_infra,
        )

        self.mcp_server = FlashMallMCPServer(
            self.db, self.search, self.promo, self.cart, self.checkout
        )
        self.mcp_client = FlashMallMCPClient(self.mcp_server)
        self.context_manager = ShoppingContextManager(
            max_context_tokens=900, recent_window_turns=2
        )

        self.agent = FlashMallShoppingAgent(
            self.db,
            self.search,
            self.promo,
            self.cart,
            self.checkout,
            settings,
            mcp_client=self.mcp_client,
            context_manager=self.context_manager,
            enable_llm_polish=bool(settings.llm_api_key),
        )

        if start_background_workers:
            self.relay.start_background(poll_interval_sec=0.2)

    def shutdown(self) -> None:
        self.relay.stop_background()


def create_app(
    *,
    settings: Settings | None = None,
    prefer_local_infra: bool = False,
    start_background_workers: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        container = FlashMallContainer(
            cfg,
            prefer_local_infra=prefer_local_infra,
            start_background_workers=start_background_workers,
        )
        app_instance.state.container = container
        try:
            yield
        finally:
            container.shutdown()

    app_instance = FastAPI(
        title="FlashMall MCP & Context-Engineered E-Commerce Agent API",
        version="0.2.0",
        description="基于 MCP 协议、上下文工程、LangGraph HITL 审批与高可靠交易底座的电商多轮导购 Agent 平台",
        lifespan=lifespan,
    )

    def _c() -> FlashMallContainer:
        c = getattr(app_instance.state, "container", None)
        if c is None:
            raise HTTPException(status_code=503, detail="服务容器尚未就绪")
        return c

    @app_instance.get("/health")
    def health() -> dict[str, Any]:
        c = _c()
        return {
            "status": "ok",
            "app": cfg.app_name,
            "db_mode": c.db.db_mode,
            "search_mode": c.search.search_mode,
            "cache_redis_mode": c.product_cache.redis_mode,
            "checkout_redis_mode": c.checkout.redis_mode,
            "mcp_tools_count": len(c.mcp_client.list_tools()),
            "context_budget_tokens": c.context_manager.max_context_tokens,
            "llm_polish_enabled": c.agent.enable_llm_polish,
            "catalog_products": c.product_count,
            "active_coupons": c.coupon_count,
        }

    # ---------------- 0. 标准 MCP JSON-RPC 2.0 协议端点 ----------------
    @app_instance.post("/mcp/rpc")
    def mcp_json_rpc(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        c = _c()
        return c.mcp_server.handle_rpc(payload)

    @app_instance.get("/api/v1/mcp/tools")
    def list_mcp_tools() -> dict[str, Any]:
        c = _c()
        return {
            "tools": c.mcp_client.list_tools(),
            "resources": c.mcp_client.list_resources(),
        }

    # ---------------- 1. 混合分面检索与 Outbox 商品管理 ----------------
    @app_instance.post("/api/v1/products/search")
    def search_products(req: ProductSearchRequest) -> dict[str, Any]:
        c = _c()
        flt = ProductSearchFilter(
            category=req.category,
            brand=req.brand,
            min_price_cents=req.min_price_cents,
            max_price_cents=req.max_price_cents,
            min_rating=req.min_rating,
            in_stock_only=req.in_stock_only,
        )
        return c.search.search(
            req.query,
            filters=flt,
            top_k=req.top_k,
            sort_by=req.sort_by,
        ).model_dump()

    @app_instance.get("/api/v1/products/{product_id}")
    def get_product_detail(product_id: int) -> dict[str, Any]:
        c = _c()
        cached = c.product_cache.get(product_id)
        if cached is not None:
            return {**cached, "cache_hit": True}

        with c.db.get_session() as session:
            p = session.get(Product, product_id)
            if p is None:
                raise HTTPException(status_code=404, detail=f"商品 {product_id} 不存在")
            data = {
                "product_id": p.id,
                "sku": p.sku,
                "title": p.title,
                "brand": p.brand,
                "category": p.category,
                "price_cents": p.price_cents,
                "stock": p.stock,
                "sales_count": p.sales_count,
                "rating": p.rating,
                "specs": json.loads(p.specs_json) if p.specs_json else {},
                "tags": p.tags,
                "description": p.description,
                "is_active": p.is_active,
                "version": p.version,
            }
        c.product_cache.set(product_id, data)
        return {**data, "cache_hit": False}

    @app_instance.patch("/api/v1/admin/products/{product_id}")
    def admin_update_product(
        product_id: int,
        req: ProductUpdateRequest,
        sync_immediately: bool = Query(default=False),
    ) -> dict[str, Any]:
        c = _c()
        try:
            mut = c.relay.update_product_with_outbox(
                product_id,
                price_cents=req.price_cents,
                stock=req.stock,
                title=req.title,
                is_active=req.is_active,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if sync_immediately:
            c.relay.drain_pending()
        return mut

    @app_instance.post("/api/v1/admin/outbox/relay")
    def trigger_outbox_relay() -> dict[str, Any]:
        c = _c()
        published = c.relay.drain_pending()
        return {"published": published, "metrics": c.relay.metrics.snapshot()}

    # ---------------- 2. 购物车、最优优惠试算与防重下单 ----------------
    @app_instance.get("/api/v1/cart/{user_id}")
    def get_cart(user_id: str) -> dict[str, Any]:
        c = _c()
        return c.cart.get_cart_summary(user_id, include_add_ons=True).model_dump()

    @app_instance.post("/api/v1/cart/items")
    def add_cart_item(req: CartAddRequest) -> dict[str, Any]:
        c = _c()
        try:
            return c.cart.add_item(req.user_id, req.product_id, req.quantity).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app_instance.put("/api/v1/cart/items")
    def update_cart_item(req: CartUpdateRequest) -> dict[str, Any]:
        c = _c()
        return c.cart.update_quantity(req.user_id, req.product_id, req.quantity).model_dump()

    @app_instance.delete("/api/v1/cart/{user_id}")
    def clear_cart(user_id: str) -> dict[str, str]:
        c = _c()
        c.cart.clear_cart(user_id)
        return {"status": "cleared", "user_id": user_id}

    @app_instance.post("/api/v1/checkout/token")
    def issue_checkout_token(user_id: str = Query(..., min_length=1)) -> dict[str, str]:
        c = _c()
        return {"user_id": user_id, "idempotency_key": c.checkout.issue_idempotency_token(user_id)}

    @app_instance.post("/api/v1/checkout")
    def execute_checkout(req: CheckoutPayload) -> dict[str, Any]:
        c = _c()
        req_items = (
            [CheckoutRequestItem(product_id=i.product_id, quantity=i.quantity) for i in req.items]
            if req.items is not None
            else None
        )
        res = c.checkout.checkout(
            user_id=req.user_id,
            idempotency_key=req.idempotency_key,
            items=req_items,
            clear_user_cart=req.clear_user_cart,
        )
        return res.model_dump()

    @app_instance.get("/api/v1/orders")
    def list_orders(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[dict[str, Any]]:
        c = _c()
        with c.db.get_session() as session:
            stmt = select(Order).order_by(Order.created_at.desc()).limit(limit)
            if user_id:
                stmt = stmt.where(Order.user_id == user_id)
            orders = session.scalars(stmt).all()
            out: list[dict[str, Any]] = []
            for o in orders:
                o_items = session.scalars(
                    select(OrderItem).where(OrderItem.order_id == o.id)
                ).all()
                out.append(
                    {
                        "id": o.id,
                        "idempotency_key": o.idempotency_key,
                        "user_id": o.user_id,
                        "subtotal_cents": o.subtotal_cents,
                        "discount_cents": o.discount_cents,
                        "payable_cents": o.payable_cents,
                        "applied_coupons": json.loads(o.applied_coupons_json or "[]"),
                        "status": o.status,
                        "items": [
                            {
                                "product_id": it.product_id,
                                "title": it.title_snapshot,
                                "unit_price_cents": it.unit_price_cents,
                                "quantity": it.quantity,
                            }
                            for it in o_items
                        ],
                        "created_at": o.created_at.isoformat() if o.created_at else None,
                    }
                )
            return out

    # ---------------- 3. LangGraph 多轮智能导购与 HITL 人工确认 ----------------
    @app_instance.post("/api/v1/agent/chat")
    def agent_chat(req: AgentChatRequest) -> dict[str, Any]:
        c = _c()
        res = c.agent.chat(
            user_id=req.user_id,
            session_id=req.session_id,
            message=req.message,
        )
        return res.model_dump()

    @app_instance.post("/api/v1/agent/confirm")
    def agent_confirm(req: AgentConfirmRequest) -> dict[str, Any]:
        c = _c()
        res = c.agent.confirm_checkout(
            session_id=req.session_id,
            approved=req.approved,
        )
        return res.model_dump()

    # ---------------- 4. 全链路监控大盘 ----------------
    @app_instance.get("/api/v1/metrics")
    def system_metrics() -> dict[str, Any]:
        c = _c()
        with c.db.get_session() as session:
            pending_outbox = session.query(OutboxEvent).filter(OutboxEvent.status == "PENDING").count()
        return {
            "outbox_relay": {
                **c.relay.metrics.snapshot(),
                "pending_events": pending_outbox,
            },
            "checkout": c.checkout.metrics.snapshot(),
            "shopping_agent": c.agent.metrics.snapshot(),
            "loop_guard": c.agent.loop_guard.metrics.snapshot(),
            "mcp_protocol": c.mcp_server.metrics.snapshot(),
            "context_engineering": c.context_manager.metrics.snapshot(),
        }

    return app_instance


app = create_app()