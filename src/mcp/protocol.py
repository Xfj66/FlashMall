import json
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from src.db.database import DatabaseManager
from src.db.models import Coupon, Product
from src.search.hybrid_search import HybridProductSearchEngine, ProductSearchFilter
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutService
from src.trade.promotion_engine import CartLineItem, PromotionEngine

MCP_PROTOCOL_VERSION = "2025-03-26"


@dataclass
class MCPMetrics:
    rpc_requests: int = 0
    tools_listed: int = 0
    tools_called: int = 0
    resources_read: int = 0
    rpc_errors: int = 0
    compact_chars_emitted: int = 0
    raw_chars_avoided: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "rpc_requests": self.rpc_requests,
            "tools_listed": self.tools_listed,
            "tools_called": self.tools_called,
            "resources_read": self.resources_read,
            "rpc_errors": self.rpc_errors,
            "compact_chars_emitted": self.compact_chars_emitted,
            "raw_chars_avoided": self.raw_chars_avoided,
        }


class FlashMallMCPServer:
    """
    FlashMall 标准 MCP (Model Context Protocol) JSON-RPC 2.0 Server：
    - tools/list & tools/call：动态暴露混合检索、优惠求解、购物车与下单预审 6 个标准电商工具；
    - resources/list & resources/read：通过 URI 按需渐进式披露完整 SKU 规格与活动规则，压缩检索上下文体积。
    """

    def __init__(
        self,
        db: DatabaseManager,
        search_engine: HybridProductSearchEngine,
        promotion_engine: PromotionEngine,
        cart_service: CartService,
        checkout_service: CheckoutService,
    ) -> None:
        self.db = db
        self.search = search_engine
        self.promo = promotion_engine
        self.cart = cart_service
        self.checkout = checkout_service
        self.metrics = MCPMetrics()
        self._lock = threading.Lock()
        self._tool_defs = self._build_tool_definitions()
        self._resource_defs = self._build_resource_definitions()

    @staticmethod
    def _build_tool_definitions() -> list[dict[str, Any]]:
        return [
            {
                "name": "search_products",
                "description": "执行电商混合分面检索（ES BM25+向量+业务重排），返回渐进式紧凑商品卡片与券后预估价。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "用户自然语言选品查询"},
                        "category": {"type": ["string", "null"], "description": "类目过滤：laptop/phone/audio/keyboard/monitor/accessory"},
                        "brand": {"type": ["string", "null"], "description": "品牌过滤"},
                        "min_price_cents": {"type": ["integer", "null"], "description": "最低预算（分）"},
                        "max_price_cents": {"type": ["integer", "null"], "description": "最高预算（分）"},
                        "sort_by": {"type": "string", "enum": ["relevance", "price_asc", "price_desc", "sales_desc"]},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "quote_promotion",
                "description": "对指定商品组合执行平行门槛最优优惠求解（同组互斥/跨组叠加/排他券比选）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "product_id": {"type": "integer"},
                                    "quantity": {"type": "integer", "minimum": 1},
                                },
                                "required": ["product_id", "quantity"],
                            },
                        }
                    },
                    "required": ["items"],
                },
            },
            {
                "name": "cart_add_item",
                "description": "将商品加入用户购物车并返回最新最优用券与智能凑单省钱建议。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "product_id": {"type": "integer"},
                        "quantity": {"type": "integer", "minimum": 1},
                    },
                    "required": ["user_id", "product_id"],
                },
            },
            {
                "name": "get_cart_summary",
                "description": "读取用户当前购物车明细、最优优惠方案与凑单反向省钱推荐。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "include_add_ons": {"type": "boolean"},
                    },
                    "required": ["user_id"],
                },
            },
            {
                "name": "prepare_checkout_preview",
                "description": "生成带一次性幂等防重令牌的下单预审单（只读预演，不执行实际扣库存建单，交由 HITL 审批）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "product_ids": {"type": "array", "items": {"type": "integer"}},
                        "from_cart": {"type": "boolean"},
                    },
                    "required": ["user_id"],
                },
            },
        ]

    @staticmethod
    def _build_resource_definitions() -> list[dict[str, Any]]:
        return [
            {
                "uri": "flashmall://catalog/summary",
                "name": "电商在售类目概览",
                "description": "返回各类目在售商品数与价格区间摘要。",
                "mimeType": "application/json",
            },
            {
                "uri": "flashmall://products/{sku}",
                "name": "单品完整规格与实时券后价（渐进式披露）",
                "description": "按 SKU 按需拉取完整规格、详细文案、实时库存与最优优惠试算。",
                "mimeType": "application/json",
            },
            {
                "uri": "flashmall://promotions/active",
                "name": "生效促销优惠券规则",
                "description": "返回平台满减、品类叠加与排他折扣券清单。",
                "mimeType": "application/json",
            },
        ]

    # ---------------- 工具具体执行器 ----------------
    def _exec_search_products(self, args: dict[str, Any]) -> dict[str, Any]:
        flt = ProductSearchFilter(
            category=args.get("category"),
            brand=args.get("brand"),
            min_price_cents=args.get("min_price_cents"),
            max_price_cents=args.get("max_price_cents"),
        )
        resp = self.search.search(
            str(args.get("query", "")),
            filters=flt,
            top_k=int(args.get("top_k", 3)),
            sort_by=str(args.get("sort_by", "relevance")),
        )

        # 渐进式裁剪：仅向 Agent 暴露紧凑卡片，统计相对未裁剪原始文档省下的字符量
        compact_hits: list[dict[str, Any]] = []
        raw_hits: list[dict[str, Any]] = []
        for h in resp.hits:
            quote = self.promo.calculate_best_quote(
                [
                    CartLineItem(
                        product_id=h.product_id,
                        sku=h.sku,
                        title=h.title,
                        category=h.category,
                        unit_price_cents=h.price_cents,
                        quantity=1,
                    )
                ]
            )
            raw_dict = h.model_dump()
            raw_dict["estimated_payable_cents"] = quote.payable_cents
            raw_dict["estimated_discount_cents"] = quote.discount_cents
            raw_hits.append(raw_dict)

            compact_hits.append(
                {
                    "product_id": h.product_id,
                    "sku": h.sku,
                    "title": h.title,
                    "brand": h.brand,
                    "category": h.category,
                    "price_cents": h.price_cents,
                    "stock": h.stock,
                    "rating": h.rating,
                    "sales_count": h.sales_count,
                    "specs": dict(list(h.specs.items())[:3]),
                    "estimated_payable_cents": quote.payable_cents,
                    "estimated_discount_cents": quote.discount_cents,
                    "detail_resource_uri": f"flashmall://products/{h.sku}",
                }
            )

        compact_chars = len(json.dumps(compact_hits, ensure_ascii=False))
        raw_chars = len(json.dumps(raw_hits, ensure_ascii=False))
        with self._lock:
            self.metrics.compact_chars_emitted += compact_chars
            self.metrics.raw_chars_avoided += max(0, raw_chars - compact_chars)

        return {
            "query": resp.query,
            "search_mode": resp.search_mode,
            "total_hits": resp.total_hits,
            "hits": compact_hits,
            "facets": resp.facets,
            "pruning_meta": {
                "compact_chars": compact_chars,
                "raw_chars": raw_chars,
            },
        }

    def _exec_quote_promotion(self, args: dict[str, Any]) -> dict[str, Any]:
        req_items = args.get("items") or []
        line_items: list[CartLineItem] = []
        with self.db.get_session() as session:
            for item in req_items:
                p = session.get(Product, int(item["product_id"]))
                if p is not None and p.is_active:
                    line_items.append(
                        CartLineItem(
                            product_id=p.id,
                            sku=p.sku,
                            title=p.title,
                            category=p.category,
                            unit_price_cents=p.price_cents,
                            quantity=int(item.get("quantity", 1)),
                        )
                    )
        quote = self.promo.calculate_best_quote(line_items)
        return quote.model_dump()

    def _exec_cart_add_item(self, args: dict[str, Any]) -> dict[str, Any]:
        summary = self.cart.add_item(
            user_id=str(args["user_id"]),
            product_id=int(args["product_id"]),
            quantity=int(args.get("quantity", 1)),
        )
        return summary.model_dump()

    def _exec_get_cart_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        summary = self.cart.get_cart_summary(
            user_id=str(args["user_id"]),
            include_add_ons=bool(args.get("include_add_ons", True)),
        )
        return summary.model_dump()

    def _exec_prepare_checkout_preview(self, args: dict[str, Any]) -> dict[str, Any]:
        user_id = str(args["user_id"])
        product_ids = [int(pid) for pid in (args.get("product_ids") or [])]
        from_cart = bool(args.get("from_cart", not bool(product_ids)))

        line_items: list[CartLineItem] = []
        if product_ids and not from_cart:
            with self.db.get_session() as session:
                for pid in product_ids[:3]:
                    p = session.get(Product, pid)
                    if p is not None and p.is_active:
                        line_items.append(
                            CartLineItem(
                                product_id=p.id,
                                sku=p.sku,
                                title=p.title,
                                category=p.category,
                                unit_price_cents=p.price_cents,
                                quantity=1,
                            )
                        )
            source = "direct_product"
        else:
            summary = self.cart.get_cart_summary(user_id, include_add_ons=False)
            line_items = summary.items
            source = "cart"

        if not line_items:
            return {"empty": True, "source": source, "items": []}

        quote = self.promo.calculate_best_quote(line_items)
        idem_key = self.checkout.issue_idempotency_token(user_id)
        return {
            "empty": False,
            "idempotency_key": idem_key,
            "source": source,
            "items": [
                {
                    "product_id": i.product_id,
                    "sku": i.sku,
                    "title": i.title,
                    "unit_price_cents": i.unit_price_cents,
                    "quantity": i.quantity,
                }
                for i in line_items
            ],
            "subtotal_cents": quote.subtotal_cents,
            "discount_cents": quote.discount_cents,
            "payable_cents": quote.payable_cents,
            "applied_coupons": [c.model_dump() for c in quote.applied_coupons],
            "strategy_note": quote.strategy_note,
        }

    # ---------------- 资源按需读取器 ----------------
    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "flashmall://catalog/summary":
            with self.db.get_session() as session:
                prods = list(session.scalars(select(Product).where(Product.is_active.is_(True))).all())
            by_cat: dict[str, list[int]] = {}
            for p in prods:
                by_cat.setdefault(p.category, []).append(p.price_cents)
            return {
                "total_active_products": len(prods),
                "categories": {
                    cat: {"count": len(ps), "min_price_cents": min(ps), "max_price_cents": max(ps)}
                    for cat, ps in by_cat.items()
                },
            }

        if uri == "flashmall://promotions/active":
            with self.db.get_session() as session:
                coupons = list(session.scalars(select(Coupon).where(Coupon.is_active.is_(True))).all())
            return {
                "coupons": [
                    {
                        "code": c.code,
                        "name": c.name,
                        "coupon_type": c.coupon_type,
                        "min_spend_cents": c.min_spend_cents,
                        "discount_cents": c.discount_cents,
                        "discount_rate": c.discount_rate,
                        "target_category": c.target_category,
                        "stackable": c.stackable,
                        "stack_group": c.stack_group,
                    }
                    for c in coupons
                ]
            }

        if uri.startswith("flashmall://products/"):
            sku = uri.removeprefix("flashmall://products/").strip()
            with self.db.get_session() as session:
                p = session.scalar(select(Product).where(Product.sku == sku))
            if p is None:
                raise KeyError(f"Resource not found: {uri}")
            quote = self.promo.calculate_best_quote(
                [
                    CartLineItem(
                        product_id=p.id,
                        sku=p.sku,
                        title=p.title,
                        category=p.category,
                        unit_price_cents=p.price_cents,
                        quantity=1,
                    )
                ]
            )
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
                "specs": json.loads(p.specs_json) if p.specs_json else {},
                "tags": p.tags,
                "description": p.description,
                "estimated_payable_cents": quote.payable_cents,
                "estimated_discount_cents": quote.discount_cents,
                "promotion_note": quote.strategy_note,
            }

        raise KeyError(f"Unsupported MCP resource URI: {uri}")

    # ---------------- JSON-RPC 2.0 统一调度入口 ----------------
    def handle_rpc(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id", str(uuid.uuid4()))
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        with self._lock:
            self.metrics.rpc_requests += 1

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {"name": "flashmall-mcp-server", "version": "0.2.0"},
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"subscribe": False}},
                }
            elif method == "tools/list":
                with self._lock:
                    self.metrics.tools_listed += 1
                result = {"tools": self._tool_defs}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = dict(params.get("arguments") or {})
                dispatch = {
                    "search_products": self._exec_search_products,
                    "quote_promotion": self._exec_quote_promotion,
                    "cart_add_item": self._exec_cart_add_item,
                    "get_cart_summary": self._exec_get_cart_summary,
                    "prepare_checkout_preview": self._exec_prepare_checkout_preview,
                }
                if tool_name not in dispatch:
                    raise ValueError(f"Unknown MCP tool: {tool_name}")
                with self._lock:
                    self.metrics.tools_called += 1
                data = dispatch[tool_name](tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                    "structuredContent": data,
                    "isError": False,
                }
            elif method == "resources/list":
                result = {"resources": self._resource_defs}
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                with self._lock:
                    self.metrics.resources_read += 1
                data = self._read_resource(uri)
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data, ensure_ascii=False),
                        }
                    ]
                }
            else:
                with self._lock:
                    self.metrics.rpc_errors += 1
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            with self._lock:
                self.metrics.rpc_errors += 1
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32002, "message": str(exc)},
            }
        except Exception as exc:
            with self._lock:
                self.metrics.rpc_errors += 1
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }


class FlashMallMCPClient:
    """
    FlashMall MCP Client：经 JSON-RPC 2.0 协议动态发现与调用 MCP Server 工具及资源。
    """

    def __init__(self, server: FlashMallMCPServer) -> None:
        self.server = server
        self._tool_cache: list[dict[str, Any]] | None = None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:10],
            "method": method,
            "params": params or {},
        }
        resp = self.server.handle_rpc(req)
        if "error" in resp:
            raise RuntimeError(f"MCP RPC Error ({resp['error']['code']}): {resp['error']['message']}")
        return resp["result"]

    def initialize(self) -> dict[str, Any]:
        return self._rpc("initialize")

    def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._tool_cache is None or refresh:
            self._tool_cache = self._rpc("tools/list")["tools"]
        return list(self._tool_cache)

    def compact_tool_index(self) -> str:
        """生成面向 Context P0 的极简 MCP 工具目录摘要（避免全量 JSON Schema 挤占上下文）。"""
        tools = self.list_tools()
        return " | ".join(
            f"{t['name']}({','.join(t['inputSchema'].get('properties', {}).keys())})"
            for t in tools
        )

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "structuredContent" in res:
            return dict(res["structuredContent"])
        text = res["content"][0]["text"]
        return json.loads(text)

    def list_resources(self) -> list[dict[str, Any]]:
        return list(self._rpc("resources/list")["resources"])

    def read_resource(self, uri: str) -> dict[str, Any]:
        res = self._rpc("resources/read", {"uri": uri})
        return json.loads(res["contents"][0]["text"])