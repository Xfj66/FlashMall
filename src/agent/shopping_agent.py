import json
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.agent.context_manager import ShoppingContextManager
from src.agent.loop_guard import ToolLoopGuard
from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Product
from src.mcp.protocol import FlashMallMCPClient, FlashMallMCPServer
from src.search.hybrid_search import HybridProductSearchEngine
from src.trade.cart_service import CartService
from src.trade.checkout_service import CheckoutRequestItem, CheckoutService
from src.trade.promotion_engine import PromotionEngine

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "laptop": ("笔记本", "轻薄本", "游戏本", "电脑", "macbook", "thinkbook", "redmibook", "magicbook", "拯救者", "无界"),
    "phone": ("手机", "iphone", "小米15", "小米 15", "k80", "一加", "mate 70", "mate70", "旗舰机"),
    "audio": ("耳机", "降噪耳机", "降噪", "airpods", "头戴", "入耳", "骨传导", "索尼", "漫步者", "韶音", "buds"),
    "keyboard": ("键盘", "机械键盘", "静音轴", "茶轴", "keychron", "vgn", "mx keys", "狼蛛"),
    "monitor": ("显示器", "外接屏", "4k屏", "2k屏", "戴尔", "a27u", "hkc", "lg"),
    "accessory": ("充电宝", "移动电源", "充电头", "氮化镓", "扩展坞", "转接头", "鼠标", "固态硬盘", "ssd", "酷态科", "安克", "绿联", "毒蝰", "致态"),
}

BRAND_KEYWORDS: dict[str, tuple[str, ...]] = {
    "联想": ("联想", "thinkbook", "拯救者"),
    "小米": ("小米", "红米", "redmi"),
    "荣耀": ("荣耀", "magicbook"),
    "苹果": ("苹果", "apple", "macbook", "iphone", "airpods"),
    "机械革命": ("机械革命", "无界"),
    "一加": ("一加", "oneplus"),
    "华为": ("华为", "mate"),
    "索尼": ("索尼", "sony", "xm5"),
    "漫步者": ("漫步者", "w820nb"),
    "韶音": ("韶音", "openrun"),
    "Keychron": ("keychron",),
    "VGN": ("vgn",),
    "罗技": ("罗技", "logitech", "mx master", "mx keys"),
    "狼蛛": ("狼蛛", "f75"),
    "戴尔": ("戴尔", "dell", "u2723qe"),
    "HKC": ("hkc",),
    "LG": ("lg", "27up850"),
    "酷态科": ("酷态科",),
    "安克": ("安克", "anker"),
    "绿联": ("绿联",),
    "雷蛇": ("雷蛇", "毒蝰"),
    "致态": ("致态", "tiplus"),
}

APPROVE_RE = re.compile(r"^(确认|同意|好的确认|确认下单|立即下单|提交吧|买吧|就这个下单|ok|yes)", re.IGNORECASE)
REJECT_RE = re.compile(r"^(取消|算了|不买了|拒绝|放弃|先不下单|不要了|no|cancel)", re.IGNORECASE)
CHECKOUT_RE = re.compile(r"(下单|结算|结账|直接买|帮我买|立刻买|提交订单|付款|支付)")
ADD_CART_RE = re.compile(r"(加购|加入购物车|放进购物车|添加到购物车)")
CART_COUPON_RE = re.compile(r"(购物车|凑单|优惠券|怎么买最划算|最省钱|算一下总价|用券)")
COMPARE_RE = re.compile(r"(对比|比较|区别|差异|哪个好|选哪款|pk)", re.IGNORECASE)

MAX_PRICE_PATTERNS = [
    re.compile(r"(?:预算|不超过|最多|控制在|压到|低于|小于)?\s*(\d{2,5})\s*(?:元|块)?\s*(?:以内|以下|内|左右)"),
    re.compile(r"(?:预算|不超过|最多|控制在|压到|低于|小于)\s*(\d{2,5})\s*(?:元|块)?"),
    re.compile(r"(\d{2,5})\s*(?:元|块)档"),
]
MIN_PRICE_RE = re.compile(r"(\d{2,5})\s*(?:元|块)?\s*(?:以上|起|起步)")
MODIFIER_PREFIXES = ("给", "配", "连", "替", "供", "适配")


class ShoppingSlots(BaseModel):
    """跨轮次持久化的用户选品需求槽位。"""

    category: str | None = None
    brand: str | None = None
    max_price_cents: int | None = None
    min_price_cents: int | None = None
    keywords: list[str] = Field(default_factory=list)
    sort_by: str = "relevance"


class PendingOrderApproval(BaseModel):
    """Human-in-the-Loop 下单前人工确认单快照。"""

    idempotency_key: str
    source: str  # "direct_product" | "cart"
    items: list[dict[str, Any]]
    subtotal_cents: int
    discount_cents: int
    payable_cents: int
    applied_coupons: list[dict[str, Any]] = Field(default_factory=list)
    strategy_note: str = ""


class ShoppingAgentResponse(BaseModel):
    session_id: str
    intent: str
    slots: ShoppingSlots
    reply: str
    recommended_products: list[dict[str, Any]] = Field(default_factory=list)
    compared_products: list[dict[str, Any]] = Field(default_factory=list)
    awaiting_confirmation: bool = False
    pending_approval: PendingOrderApproval | None = None
    checkout_result: dict[str, Any] | None = None
    tool_calls_used: list[str] = Field(default_factory=list)
    mcp_calls_used: list[str] = Field(default_factory=list)
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    loop_guard_triggered: bool = False
    trace_steps: list[str] = Field(default_factory=list)


@dataclass
class ShoppingAgentMetrics:
    total_turns: int = 0
    hitl_interrupts_triggered: int = 0
    hitl_approved: int = 0
    hitl_rejected: int = 0
    unauthorized_orders_prevented: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "total_turns": self.total_turns,
            "hitl_interrupts_triggered": self.hitl_interrupts_triggered,
            "hitl_approved": self.hitl_approved,
            "hitl_rejected": self.hitl_rejected,
            "unauthorized_orders_prevented": self.unauthorized_orders_prevented,
        }


class ShoppingAgentState(TypedDict, total=False):
    user_id: str
    session_id: str
    turn_id: str
    message: str
    intent: str
    slots: dict[str, Any]
    category_switched: bool
    old_category: str | None
    last_recommended_ids: list[int]
    recommended_products: list[dict[str, Any]]
    compared_products: list[dict[str, Any]]
    awaiting_confirmation: bool
    pending_approval: dict[str, Any] | None
    approval_decision: str | None
    checkout_result: dict[str, Any] | None
    tool_calls_used: list[str]
    mcp_calls_used: list[str]
    context_snapshot: dict[str, Any]
    raw_observation_chars: int
    loop_guard_triggered: bool
    draft_reply: str
    final_reply: str
    trace_steps: list[str]


class FlashMallShoppingAgent:
    """
    FlashMall 多轮智能导购与可控交易 Agent（LangGraph + MCP 协议 + Context Engineering + HITL）：
    - 所有检索/比价/加购/预审均经标准 MCP Client（tools/list, tools/call, resources/read）执行；
    - 通过 ShoppingContextManager 实现分层 Token 预算、工具输出渐进式裁剪与跨品类上下文隔离；
    - 通过 interrupt_before=['execute_checkout'] + ToolLoopGuard 保障零越权下单与防死循环。
    """

    def __init__(
        self,
        db: DatabaseManager,
        search_engine: HybridProductSearchEngine,
        promotion_engine: PromotionEngine,
        cart_service: CartService,
        checkout_service: CheckoutService,
        settings: Settings | None = None,
        *,
        mcp_client: FlashMallMCPClient | None = None,
        context_manager: ShoppingContextManager | None = None,
        loop_guard: ToolLoopGuard | None = None,
        enable_llm_polish: bool = False,
    ) -> None:
        self.db = db
        self.search = search_engine
        self.promo = promotion_engine
        self.cart = cart_service
        self.checkout = checkout_service
        self.settings = settings or get_settings()

        if mcp_client is None:
            server = FlashMallMCPServer(db, search_engine, promotion_engine, cart_service, checkout_service)
            self.mcp_server = server
            self.mcp = FlashMallMCPClient(server)
        else:
            self.mcp = mcp_client
            self.mcp_server = mcp_client.server

        self.mcp.initialize()
        self.context_manager = context_manager or ShoppingContextManager(
            max_context_tokens=900, recent_window_turns=2
        )
        self.loop_guard = loop_guard or ToolLoopGuard(
            max_calls_per_turn=6, max_identical_executions=1
        )
        self.enable_llm_polish = enable_llm_polish and bool(self.settings.llm_api_key)
        self._llm = None

        self.checkpointer = MemorySaver()
        self.metrics = ShoppingAgentMetrics()
        self._metrics_lock = threading.Lock()
        self.graph = self._build_graph()

    def _get_llm(self) -> Any | None:
        if not self.enable_llm_polish:
            return None
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
                temperature=0.2,
                timeout=15.0,
            )
        return self._llm

    # ---------------- 品类消歧（主体名词优先）、槽位解析与实体消解 ----------------
    @staticmethod
    def _detect_primary_category(msg_lower: str) -> str | None:
        """
        基于中心语位置与介词修饰降权进行品类消歧：
        例如“能给笔记本快充且可上飞机的充电宝”中，“笔记本”前带介词“给”（降权），
        而“充电宝”位于最后一个“的”字之后的中心语位置（高加权），准确识别为 accessory。
        """
        last_de_idx = msg_lower.rfind("的")
        best_cat: str | None = None
        best_score = -10**9

        for cat, kws in CATEGORY_KEYWORDS.items():
            for kw in kws:
                pos = msg_lower.rfind(kw)
                if pos == -1:
                    continue
                end_pos = pos + len(kw)
                score = end_pos * 10 + len(kw) * 5

                # 位于句末中心语（最后一个“的”之后）显著加权
                if last_de_idx != -1 and pos > last_de_idx:
                    score += 1000

                # 被“给/配/连/替”引导的修饰对象（如“给笔记本快充”“配MacBook用”）降权
                prefix_window = msg_lower[max(0, pos - 3) : pos]
                if any(p in prefix_window for p in MODIFIER_PREFIXES):
                    score -= 600

                if score > best_score:
                    best_score = score
                    best_cat = cat

        return best_cat

    @classmethod
    def _extract_slot_updates(cls, message: str, prev_slots: ShoppingSlots) -> tuple[ShoppingSlots, bool, str | None]:
        msg_lower = message.lower()
        detected_cat = cls._detect_primary_category(msg_lower)

        detected_brand: str | None = None
        for brand, kws in BRAND_KEYWORDS.items():
            if any(kw in msg_lower for kw in kws):
                detected_brand = brand
                break

        max_price_cents: int | None = None
        if "千元内" in message or "一千元以内" in message:
            max_price_cents = 100000
        else:
            for pat in MAX_PRICE_PATTERNS:
                m = pat.search(message)
                if m:
                    max_price_cents = int(m.group(1)) * 100
                    break

        min_price_cents: int | None = None
        m_min = MIN_PRICE_RE.search(message)
        if m_min:
            min_price_cents = int(m_min.group(1)) * 100

        sort_by = prev_slots.sort_by
        if any(k in message for k in ("最便宜", "从低到高", "价格最低", "性价比最高")):
            sort_by = "price_asc"
        elif any(k in message for k in ("销量最高", "买的人最多", "最热门")):
            sort_by = "sales_desc"
        elif any(k in message for k in ("最贵", "顶配", "旗舰")):
            sort_by = "price_desc"

        old_cat = prev_slots.category
        switched_category = (
            detected_cat is not None
            and old_cat is not None
            and detected_cat != old_cat
        )
        if switched_category:
            new_slots = ShoppingSlots(
                category=detected_cat,
                brand=detected_brand,
                max_price_cents=max_price_cents,
                min_price_cents=min_price_cents,
                keywords=[message.strip()],
                sort_by=sort_by if sort_by != prev_slots.sort_by else "relevance",
            )
            return new_slots, True, old_cat

        merged_keywords = list(prev_slots.keywords)
        if message.strip() and message.strip() not in merged_keywords:
            merged_keywords.append(message.strip())

        new_slots = ShoppingSlots(
            category=detected_cat or prev_slots.category,
            brand=detected_brand or prev_slots.brand,
            max_price_cents=max_price_cents if max_price_cents is not None else prev_slots.max_price_cents,
            min_price_cents=min_price_cents if min_price_cents is not None else prev_slots.min_price_cents,
            keywords=merged_keywords[-3:],
            sort_by=sort_by,
        )
        return new_slots, False, old_cat

    @staticmethod
    def _classify_intent(message: str) -> str:
        if CHECKOUT_RE.search(message):
            return "request_checkout"
        if ADD_CART_RE.search(message):
            return "add_to_cart"
        if COMPARE_RE.search(message):
            return "compare_products"
        if CART_COUPON_RE.search(message):
            return "cart_and_coupon"
        return "search_recommend"

    def _find_mentioned_products(
        self,
        message: str,
        last_recommended_ids: list[int],
    ) -> list[Product]:
        with self.db.get_session() as session:
            all_prods = list(
                session.scalars(select(Product).where(Product.is_active.is_(True)).order_by(Product.id)).all()
            )
        prod_by_id = {p.id: p for p in all_prods}
        msg_lower = message.lower()

        matched: list[Product] = []
        seen: set[int] = set()

        for p in all_prods:
            if p.sku.lower() in msg_lower and p.id not in seen:
                matched.append(p)
                seen.add(p.id)

        model_aliases: list[tuple[str, str]] = [
            ("FM-LAP-001", "thinkbook"),
            ("FM-LAP-002", "redmibook"),
            ("FM-LAP-003", "magicbook"),
            ("FM-LAP-004", "macbook"),
            ("FM-LAP-005", "拯救者"),
            ("FM-LAP-005", "y7000p"),
            ("FM-LAP-006", "无界14x"),
            ("FM-LAP-006", "机械革命"),
            ("FM-PHN-001", "小米15"),
            ("FM-PHN-001", "小米 15"),
            ("FM-PHN-002", "k80"),
            ("FM-PHN-003", "iphone 16"),
            ("FM-PHN-003", "iphone16"),
            ("FM-PHN-004", "一加"),
            ("FM-PHN-004", "ace 5"),
            ("FM-PHN-005", "mate 70"),
            ("FM-PHN-005", "mate70"),
            ("FM-AUD-001", "xm5"),
            ("FM-AUD-002", "airpods"),
            ("FM-AUD-003", "w820nb"),
            ("FM-AUD-003", "漫步者"),
            ("FM-AUD-004", "buds 6"),
            ("FM-AUD-005", "韶音"),
            ("FM-KBD-001", "keychron"),
            ("FM-KBD-001", "k2 pro"),
            ("FM-KBD-002", "vgn"),
            ("FM-KBD-002", "s99"),
            ("FM-KBD-003", "mx keys"),
            ("FM-KBD-004", "狼蛛"),
            ("FM-KBD-004", "f75"),
            ("FM-MON-001", "u2723qe"),
            ("FM-MON-001", "戴尔"),
            ("FM-MON-002", "a27u"),
            ("FM-MON-003", "hkc"),
            ("FM-MON-003", "g27h2"),
            ("FM-MON-004", "27up850"),
            ("FM-ACC-001", "酷态科"),
            ("FM-ACC-001", "电能柱"),
            ("FM-ACC-002", "安克"),
            ("FM-ACC-002", "氮化镓"),
            ("FM-ACC-003", "绿联"),
            ("FM-ACC-003", "扩展坞"),
            ("FM-ACC-004", "master 3s"),
            ("FM-ACC-005", "毒蝰"),
            ("FM-ACC-006", "致态"),
        ]
        sku_to_prod = {p.sku: p for p in all_prods}
        for sku, alias in model_aliases:
            if alias in msg_lower and sku in sku_to_prod:
                p = sku_to_prod[sku]
                if p.id not in seen:
                    matched.append(p)
                    seen.add(p.id)

        if not matched and last_recommended_ids:
            if any(k in message for k in ("前两款", "这两款", "两款", "它们")):
                for pid in last_recommended_ids[:2]:
                    if pid in prod_by_id and pid not in seen:
                        matched.append(prod_by_id[pid])
                        seen.add(pid)
            elif any(k in message for k in ("前三款", "这三款")):
                for pid in last_recommended_ids[:3]:
                    if pid in prod_by_id and pid not in seen:
                        matched.append(prod_by_id[pid])
                        seen.add(pid)
            else:
                ordinal_map = [("第一", 0), ("第1", 0), ("第二", 1), ("第2", 1), ("第三", 2), ("第3", 2)]
                for label, idx in ordinal_map:
                    if label in message and idx < len(last_recommended_ids):
                        pid = last_recommended_ids[idx]
                        if pid in prod_by_id and pid not in seen:
                            matched.append(prod_by_id[pid])
                            seen.add(pid)
                if not matched and any(k in message for k in ("这款", "这台", "这个", "它", "上面那个", "刚才那个")):
                    pid = last_recommended_ids[0]
                    if pid in prod_by_id:
                        matched.append(prod_by_id[pid])
                        seen.add(pid)

        return matched

    # ---------------- 构建 LangGraph 状态图 ----------------
    def _build_graph(self):
        def understand_turn_node(state: ShoppingAgentState) -> dict[str, Any]:
            prev_slots = ShoppingSlots(**state["slots"]) if state.get("slots") else ShoppingSlots()
            msg = state["message"]
            new_slots, switched, old_cat = self._extract_slot_updates(msg, prev_slots)
            intent = self._classify_intent(msg)

            # 跨品类切换 -> 触发 ContextManager 隔离旧品类活跃上下文
            isolated = False
            if switched:
                isolated = self.context_manager.isolate_on_category_switch(
                    state["session_id"], old_cat, new_slots.category
                )

            # 组装分层受控上下文（P0 紧凑 MCP 工具索引 + P1 槽位 + P2 滑窗 + P3 折叠摘要）
            full_schema_chars = len(json.dumps(self.mcp.list_tools(), ensure_ascii=False))
            ctx_snap = self.context_manager.assemble_context(
                session_id=state["session_id"],
                mcp_tool_index=self.mcp.compact_tool_index(),
                slots=new_slots.model_dump(),
                pending_approval=state.get("pending_approval"),
                current_message=msg,
                full_mcp_schemas_chars=full_schema_chars,
            )

            trace = list(state.get("trace_steps", []))
            trace.append(
                f"understand:intent={intent},cat={new_slots.category},max_price={new_slots.max_price_cents},"
                f"switched={switched},isolated={isolated},ctx_tok={ctx_snap['managed_tokens']}/{ctx_snap['budget_tokens']}"
            )
            return {
                "intent": intent,
                "slots": new_slots.model_dump(),
                "category_switched": switched,
                "old_category": old_cat,
                "context_snapshot": ctx_snap,
                "trace_steps": trace,
            }

        def plan_and_act_node(state: ShoppingAgentState) -> dict[str, Any]:
            turn_id = state["turn_id"]
            user_id = state["user_id"]
            msg = state["message"]
            intent = state["intent"]
            slots = ShoppingSlots(**state["slots"])
            last_rec_ids = list(state.get("last_recommended_ids", []))
            tools_used = list(state.get("tool_calls_used", []))
            mcp_used = list(state.get("mcp_calls_used", []))
            trace = list(state.get("trace_steps", []))
            guard_triggered = bool(state.get("loop_guard_triggered", False))
            raw_obs_chars = 0

            self.loop_guard.reset_turn(turn_id)

            def _call_mcp_tool(tool_name: str, args: dict[str, Any]):
                nonlocal guard_triggered, raw_obs_chars
                res = self.loop_guard.execute(
                    turn_id,
                    f"mcp:{tool_name}",
                    args,
                    lambda: self.mcp.call_tool(tool_name, args),
                )
                tools_used.append(f"{tool_name}:{res.reason}")
                mcp_used.append(f"tools/call:{tool_name}")
                if not res.allowed:
                    guard_triggered = True
                if isinstance(res.value, dict):
                    pm = res.value.get("pruning_meta")
                    if isinstance(pm, dict):
                        raw_obs_chars += int(pm.get("raw_chars", 0))
                    else:
                        raw_obs_chars += len(json.dumps(res.value, ensure_ascii=False))
                return res

            def _read_mcp_resource(uri: str):
                nonlocal guard_triggered, raw_obs_chars
                res = self.loop_guard.execute(
                    turn_id,
                    "mcp:resources/read",
                    {"uri": uri},
                    lambda: self.mcp.read_resource(uri),
                )
                tools_used.append(f"resource:{uri}:{res.reason}")
                mcp_used.append(f"resources/read:{uri}")
                if not res.allowed:
                    guard_triggered = True
                if isinstance(res.value, dict):
                    raw_obs_chars += len(json.dumps(res.value, ensure_ascii=False))
                return res

            # ---------- 分支 1：结构化比价（经 MCP resources/read 渐进式拉取完整参数） ----------
            if intent == "compare_products":
                targets = self._find_mentioned_products(msg, last_rec_ids)
                if len(targets) < 2:
                    q_text = " ".join(slots.keywords) or msg
                    sr = _call_mcp_tool(
                        "search_products",
                        {
                            "query": q_text,
                            "category": slots.category,
                            "brand": slots.brand,
                            "max_price_cents": slots.max_price_cents,
                            "min_price_cents": slots.min_price_cents,
                            "sort_by": slots.sort_by,
                            "top_k": 3,
                        },
                    )
                    if sr.value:
                        with self.db.get_session() as session:
                            for hit in sr.value.get("hits", []):
                                p = session.get(Product, int(hit["product_id"]))
                                if p and all(t.id != p.id for t in targets):
                                    targets.append(p)
                                if len(targets) >= 2:
                                    break

                if len(targets) < 2:
                    return {
                        "draft_reply": "请指定至少两款商品名称，或先告诉我您的选购品类与预算，我为您生成参数与优惠对比表。",
                        "tool_calls_used": tools_used,
                        "mcp_calls_used": mcp_used,
                        "raw_observation_chars": raw_obs_chars,
                        "loop_guard_triggered": guard_triggered,
                        "trace_steps": [*trace, "compare:insufficient_targets"],
                    }

                compared_list: list[dict[str, Any]] = []
                rows: list[str] = [
                    "### 商品核心参数与最优券后价对比（经 MCP Resource 按需披露）",
                    "| 商品型号 | 标价 | 最优券后预估 | 评分 / 销量 | 核心规格 |",
                    "| :--- | :---: | :---: | :---: | :--- |",
                ]
                for p in targets[:3]:
                    r_res = _read_mcp_resource(f"flashmall://products/{p.sku}")
                    detail = r_res.value or {}
                    compared_list.append(detail)
                    spec_str = " / ".join(f"{k}:{v}" for k, v in list((detail.get("specs") or {}).items())[:4])
                    rows.append(
                        f"| **{detail['title'][:26]}** (`{detail['sku']}`) | ¥{detail['price_cents']/100:.0f} | "
                        f"**¥{detail['estimated_payable_cents']/100:.2f}** (省¥{detail['estimated_discount_cents']/100:.0f}) | "
                        f"⭐{detail['rating']} / {detail['sales_count']} | {spec_str} |"
                    )

                cheapest = min(compared_list, key=lambda x: x["estimated_payable_cents"])
                highest_rated = max(compared_list, key=lambda x: (x["rating"], x["sales_count"]))
                rows.append(
                    f"\n**导购建议**：追求极致预算性价比优先选 **{cheapest['title'][:22]}**（券后 ¥{cheapest['estimated_payable_cents']/100:.2f}）；"
                    f"注重综合体验与口碑优先选 **{highest_rated['title'][:22]}**（评分 {highest_rated['rating']}）。"
                )
                return {
                    "compared_products": compared_list,
                    "last_recommended_ids": [c["product_id"] for c in compared_list],
                    "draft_reply": "\n".join(rows),
                    "tool_calls_used": tools_used,
                    "mcp_calls_used": mcp_used,
                    "raw_observation_chars": raw_obs_chars,
                    "loop_guard_triggered": guard_triggered,
                    "trace_steps": [*trace, f"compare:count={len(compared_list)}"],
                }

            # ---------- 分支 2：加入购物车（经 MCP cart_add_item） ----------
            if intent == "add_to_cart":
                targets = self._find_mentioned_products(msg, last_rec_ids)
                if not targets:
                    return {
                        "draft_reply": "请告诉我具体要加入购物车的商品型号（或直接说“把第一款加入购物车”）。",
                        "tool_calls_used": tools_used,
                        "mcp_calls_used": mcp_used,
                        "raw_observation_chars": raw_obs_chars,
                        "loop_guard_triggered": guard_triggered,
                        "trace_steps": [*trace, "add_cart:no_target"],
                    }

                summary = None
                added_titles: list[str] = []
                for p in targets[:2]:
                    res = _call_mcp_tool(
                        "cart_add_item",
                        {"user_id": user_id, "product_id": p.id, "quantity": 1},
                    )
                    if res.value is not None:
                        summary = res.value
                        added_titles.append(p.title)

                if summary is None:
                    return {
                        "draft_reply": "加购未能执行，请稍后重试。",
                        "tool_calls_used": tools_used,
                        "mcp_calls_used": mcp_used,
                        "raw_observation_chars": raw_obs_chars,
                        "loop_guard_triggered": guard_triggered,
                        "trace_steps": [*trace, "add_cart:failed"],
                    }

                q = summary["quote"]
                addons = summary.get("add_on_suggestions") or []
                lines = [
                    f"已为您将 **{'、'.join(added_titles)}** 加入购物车！",
                    f"- **当前商品原价**：¥{q['subtotal_cents'] / 100:.2f}",
                    f"- **最优用券方案**：{q['strategy_note']}",
                    f"- **预计实付金额**：**¥{q['payable_cents'] / 100:.2f}**",
                ]
                if addons:
                    best = addons[0]
                    if best["net_extra_cost_cents"] < 0:
                        lines.append(
                            f"\n💡 **强烈推荐凑单省钱**：再加购 **《{best['product_title']}》**（¥{best['product_price_cents']/100:.2f}）"
                            f"即可触发【{best['target_coupon_name']}】，凑单后总实付反而降至 **¥{best['new_payable_cents']/100:.2f}**"
                            f"（**净省 ¥{abs(best['net_extra_cost_cents'])/100:.2f}**）！"
                        )
                    else:
                        lines.append(
                            f"\n💡 **凑单参考**：差 ¥{best['gap_cents']/100:.2f} 可用【{best['target_coupon_name']}】，"
                            f"可搭配《{best['product_title']}》（净增 ¥{best['net_extra_cost_cents']/100:.2f}）。"
                        )
                return {
                    "draft_reply": "\n".join(lines),
                    "tool_calls_used": tools_used,
                    "mcp_calls_used": mcp_used,
                    "raw_observation_chars": raw_obs_chars,
                    "loop_guard_triggered": guard_triggered,
                    "trace_steps": [*trace, f"add_cart:added={len(added_titles)},addons={len(addons)}"],
                }

            # ---------- 分支 3：查看购物车与智能凑单（经 MCP get_cart_summary） ----------
            if intent == "cart_and_coupon":
                res = _call_mcp_tool(
                    "get_cart_summary",
                    {"user_id": user_id, "include_add_ons": True},
                )
                summary = res.value
                if summary is None or not summary.get("items"):
                    return {
                        "draft_reply": "您的购物车目前为空。可以先告诉我预算和品类需求，我帮您挑好商品并测算最划算的满减组合。",
                        "tool_calls_used": tools_used,
                        "mcp_calls_used": mcp_used,
                        "raw_observation_chars": raw_obs_chars,
                        "loop_guard_triggered": guard_triggered,
                        "trace_steps": [*trace, "cart:empty"],
                    }

                q = summary["quote"]
                addons = summary.get("add_on_suggestions") or []
                lines = ["### 当前购物车最优优惠试算"]
                for it in summary["items"]:
                    lines.append(f"- {it['title']} × {it['quantity']}（单价 ¥{it['unit_price_cents']/100:.2f}）")
                lines.append(
                    f"\n- **原价合计**：¥{q['subtotal_cents']/100:.2f} ｜ "
                    f"**立减**：¥{q['discount_cents']/100:.2f} ｜ "
                    f"**实付**：**¥{q['payable_cents']/100:.2f}**"
                )
                lines.append(f"- **用券说明**：{q['strategy_note']}")

                if addons:
                    lines.append("\n### 智能凑单推荐")
                    for sug in addons[:2]:
                        delta_desc = (
                            f"**反而少付 ¥{abs(sug['net_extra_cost_cents'])/100:.2f}**"
                            if sug["net_extra_cost_cents"] < 0
                            else f"净多付 ¥{sug['net_extra_cost_cents']/100:.2f}"
                        )
                        lines.append(
                            f"- 凑单 **《{sug['product_title']}》**（¥{sug['product_price_cents']/100:.2f}）触发【{sug['target_coupon_name']}】，"
                            f"凑单后实付 **¥{sug['new_payable_cents']/100:.2f}**（{delta_desc}）"
                        )
                return {
                    "draft_reply": "\n".join(lines),
                    "tool_calls_used": tools_used,
                    "mcp_calls_used": mcp_used,
                    "raw_observation_chars": raw_obs_chars,
                    "loop_guard_triggered": guard_triggered,
                    "trace_steps": [*trace, f"cart:items={len(summary['items'])},addons={len(addons)}"],
                }

            # ---------- 分支 4：发起下单 -> 经 MCP prepare_checkout_preview 预审并触发 HITL 挂起 ----------
            if intent == "request_checkout":
                targets = self._find_mentioned_products(msg, last_rec_ids)
                prev_res = _call_mcp_tool(
                    "prepare_checkout_preview",
                    {
                        "user_id": user_id,
                        "product_ids": [p.id for p in targets[:2]],
                        "from_cart": not bool(targets),
                    },
                )
                preview = prev_res.value or {"empty": True}
                if preview.get("empty"):
                    return {
                        "draft_reply": "当前购物车为空且未识别到指定商品，请先选择商品或加入购物车后再发起下单。",
                        "tool_calls_used": tools_used,
                        "mcp_calls_used": mcp_used,
                        "raw_observation_chars": raw_obs_chars,
                        "loop_guard_triggered": guard_triggered,
                        "trace_steps": [*trace, "checkout_prepare:empty"],
                    }

                approval = PendingOrderApproval(
                    idempotency_key=preview["idempotency_key"],
                    source=preview["source"],
                    items=preview["items"],
                    subtotal_cents=preview["subtotal_cents"],
                    discount_cents=preview["discount_cents"],
                    payable_cents=preview["payable_cents"],
                    applied_coupons=preview["applied_coupons"],
                    strategy_note=preview["strategy_note"],
                )

                with self._metrics_lock:
                    self.metrics.hitl_interrupts_triggered += 1
                    self.metrics.unauthorized_orders_prevented += 1

                item_lines = "\n".join(
                    f"- {it['title']} × {it['quantity']}（¥{it['unit_price_cents']/100:.2f}）"
                    for it in approval.items
                )
                confirm_msg = (
                    f"### ⚠️ 下单前人工确认（Human-in-the-Loop）\n"
                    f"为防止误下单，系统已暂挂本次交易并生成一次性防重令牌 `{approval.idempotency_key}`：\n"
                    f"{item_lines}\n\n"
                    f"- **商品原价**：¥{approval.subtotal_cents/100:.2f} ｜ **最优满减**：-¥{approval.discount_cents/100:.2f}\n"
                    f"- **最终应付**：**¥{approval.payable_cents/100:.2f}**（{approval.strategy_note}）\n\n"
                    f"请回复 **「确认下单」** 完成扣库建单，或回复 **「取消」** 放弃本次交易。"
                )
                return {
                    "awaiting_confirmation": True,
                    "pending_approval": approval.model_dump(),
                    "draft_reply": confirm_msg,
                    "final_reply": confirm_msg,
                    "tool_calls_used": tools_used,
                    "mcp_calls_used": mcp_used,
                    "raw_observation_chars": raw_obs_chars,
                    "loop_guard_triggered": guard_triggered,
                    "trace_steps": [*trace, f"hitl:paused_before_checkout({approval.idempotency_key})"],
                }

            # ---------- 分支 5（默认）：经 MCP search_products 执行渐进式紧凑卡片选品检索 ----------
            query_text = " ".join(slots.keywords) if slots.keywords else msg
            sr = _call_mcp_tool(
                "search_products",
                {
                    "query": query_text,
                    "category": slots.category,
                    "brand": slots.brand,
                    "max_price_cents": slots.max_price_cents,
                    "min_price_cents": slots.min_price_cents,
                    "sort_by": slots.sort_by,
                    "top_k": 3,
                },
            )
            hits: list[dict[str, Any]] = (sr.value or {}).get("hits", [])

            relaxed = False
            if not hits and (slots.max_price_cents is not None or slots.brand is not None):
                sr2 = _call_mcp_tool(
                    "search_products",
                    {
                        "query": query_text,
                        "category": slots.category,
                        "sort_by": "price_asc",
                        "top_k": 3,
                    },
                )
                hits = (sr2.value or {}).get("hits", [])
                relaxed = True

            if not hits:
                return {
                    "recommended_products": [],
                    "draft_reply": "暂未找到符合全部条件的在售商品，建议适当放宽预算或更换品牌关键词。",
                    "tool_calls_used": tools_used,
                    "mcp_calls_used": mcp_used,
                    "raw_observation_chars": raw_obs_chars,
                    "loop_guard_triggered": guard_triggered,
                    "trace_steps": [*trace, "search:no_hits"],
                }

            lines: list[str] = []
            if relaxed:
                lines.append("当前预算/品牌组合下暂无完全匹配的在售款，已为您自动放宽条件推荐最接近的选项：")
            else:
                cond_parts: list[str] = []
                if slots.category:
                    cond_parts.append(f"品类=`{slots.category}`")
                if slots.brand:
                    cond_parts.append(f"品牌=`{slots.brand}`")
                if slots.max_price_cents:
                    cond_parts.append(f"预算≤¥{slots.max_price_cents/100:.0f}")
                cond_str = f"（筛选条件：{'，'.join(cond_parts)}）" if cond_parts else ""
                lines.append(f"结合您的需求{cond_str}，为您精选以下高匹配商品：")

            for idx, h in enumerate(hits, start=1):
                spec_preview = "、".join(f"{k}:{v}" for k, v in list((h.get("specs") or {}).items())[:3])
                lines.append(
                    f"{idx}. **{h['title']}**（`{h['sku']}`）\n"
                    f"   - 标价 ¥{h['price_cents']/100:.0f} → **券后预估 ¥{h['estimated_payable_cents']/100:.2f}**"
                    f"（省 ¥{h['estimated_discount_cents']/100:.0f}）｜评分 ⭐{h['rating']}｜库存 {h['stock']}\n"
                    f"   - 核心参数：{spec_preview}"
                )

            lines.append("\n您可以继续缩小预算、回复「对比前两款」查看详细参数，或回复「把第一款加入购物车」测算凑单方案。")
            return {
                "recommended_products": hits,
                "last_recommended_ids": [int(h["product_id"]) for h in hits],
                "draft_reply": "\n".join(lines),
                "tool_calls_used": tools_used,
                "mcp_calls_used": mcp_used,
                "raw_observation_chars": raw_obs_chars,
                "loop_guard_triggered": guard_triggered,
                "trace_steps": [*trace, f"search:hits={len(hits)},relaxed={relaxed}"],
            }

        def route_after_plan(state: ShoppingAgentState) -> Literal["checkout_gate", "finish"]:
            if state.get("awaiting_confirmation") and state.get("pending_approval"):
                return "checkout_gate"
            return "finish"

        def execute_checkout_node(state: ShoppingAgentState) -> dict[str, Any]:
            decision = state.get("approval_decision")
            pending_raw = state.get("pending_approval")
            trace = list(state.get("trace_steps", []))

            if decision != "APPROVED" or not pending_raw:
                with self._metrics_lock:
                    self.metrics.hitl_rejected += 1
                cancel_reply = "已取消本次待确认订单，未扣减任何库存与金额。如需继续选品请随时告诉我。"
                return {
                    "awaiting_confirmation": False,
                    "pending_approval": None,
                    "checkout_result": None,
                    "draft_reply": cancel_reply,
                    "trace_steps": [*trace, f"hitl:rejected({decision})"],
                }

            pending = PendingOrderApproval(**pending_raw)
            req_items = (
                None
                if pending.source == "cart"
                else [
                    CheckoutRequestItem(product_id=int(i["product_id"]), quantity=int(i["quantity"]))
                    for i in pending.items
                ]
            )
            res = self.checkout.checkout(
                user_id=state["user_id"],
                idempotency_key=pending.idempotency_key,
                items=req_items,
                clear_user_cart=(pending.source == "cart"),
            )
            with self._metrics_lock:
                self.metrics.hitl_approved += 1

            if res.success:
                reply = (
                    f"✅ **人工确认通过，下单成功！**\n"
                    f"- **订单编号**：`{res.order_id}`（幂等令牌：`{res.idempotency_key}`）\n"
                    f"- **原价**：¥{res.subtotal_cents/100:.2f} ｜ **优惠立减**：-¥{res.discount_cents/100:.2f} ｜ "
                    f"**实付金额**：**¥{res.payable_cents/100:.2f}**\n"
                    f"- **库存同步**：已同事务写入 Outbox，搜索引擎与缓存将自动更新。"
                )
            else:
                reply = f"下单未完成（{res.code}）：{res.message}"

            return {
                "awaiting_confirmation": False,
                "pending_approval": None,
                "checkout_result": res.model_dump(),
                "draft_reply": reply,
                "trace_steps": [*trace, f"hitl:approved_executed({res.code})"],
            }

        def polish_reply_node(state: ShoppingAgentState) -> dict[str, Any]:
            draft = state.get("draft_reply", "")
            final_text = draft
            llm = self._get_llm()
            if llm is not None:
                try:
                    ctx_prompt = (state.get("context_snapshot") or {}).get("assembled_prompt", "")
                    resp = llm.invoke(
                        [
                            SystemMessage(
                                content=(
                                    "你是 FlashMall 专业数码导购助手。请严格保留所有 SKU、价格、优惠金额、订单号与事实不变，"
                                    "结合受控上下文将以下系统导购结果润色得更自然清晰，禁止编造未列出的参数或额外折扣。\n\n"
                                    f"{ctx_prompt}"
                                )
                            ),
                            HumanMessage(content=f"用户输入：{state.get('message', '')}\n\n导购结果：\n{draft}"),
                        ]
                    )
                    final_text = str(resp.content).strip() or draft
                except Exception:
                    final_text = draft

            # 将本轮写入 ContextManager（自动维护滑动窗口与历史折叠）
            slots = state.get("slots") or {}
            cards = state.get("recommended_products") or state.get("compared_products") or []
            self.context_manager.record_turn(
                session_id=state["session_id"],
                category=slots.get("category"),
                intent=state.get("intent", "search_recommend"),
                user_message=state.get("message", ""),
                assistant_reply=final_text,
                compact_cards=cards,
                raw_observation_chars=int(state.get("raw_observation_chars", 0)),
            )
            return {"final_reply": final_text}

        builder = StateGraph(ShoppingAgentState)
        builder.add_node("understand_turn", understand_turn_node)
        builder.add_node("plan_and_act", plan_and_act_node)
        builder.add_node("execute_checkout", execute_checkout_node)
        builder.add_node("polish_reply", polish_reply_node)

        builder.add_edge(START, "understand_turn")
        builder.add_edge("understand_turn", "plan_and_act")
        builder.add_conditional_edges(
            "plan_and_act",
            route_after_plan,
            {
                "checkout_gate": "execute_checkout",
                "finish": "polish_reply",
            },
        )
        builder.add_edge("execute_checkout", "polish_reply")
        builder.add_edge("polish_reply", END)

        return builder.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["execute_checkout"],
        )

    def _to_response(self, session_id: str, state: dict[str, Any]) -> ShoppingAgentResponse:
        pending = (
            PendingOrderApproval(**state["pending_approval"])
            if state.get("pending_approval")
            else None
        )
        return ShoppingAgentResponse(
            session_id=session_id,
            intent=state.get("intent", "search_recommend"),
            slots=ShoppingSlots(**state["slots"]) if state.get("slots") else ShoppingSlots(),
            reply=state.get("final_reply") or state.get("draft_reply", ""),
            recommended_products=state.get("recommended_products", []),
            compared_products=state.get("compared_products", []),
            awaiting_confirmation=bool(state.get("awaiting_confirmation", False)),
            pending_approval=pending,
            checkout_result=state.get("checkout_result"),
            tool_calls_used=state.get("tool_calls_used", []),
            mcp_calls_used=state.get("mcp_calls_used", []),
            context_snapshot=state.get("context_snapshot") or {},
            loop_guard_triggered=bool(state.get("loop_guard_triggered", False)),
            trace_steps=state.get("trace_steps", []),
        )

    def confirm_checkout(self, *, session_id: str, approved: bool) -> ShoppingAgentResponse:
        config = {"configurable": {"thread_id": session_id}}
        snap = self.graph.get_state(config)
        if "execute_checkout" not in (snap.next or ()):
            return ShoppingAgentResponse(
                session_id=session_id,
                intent="confirm_checkout",
                slots=ShoppingSlots(**snap.values["slots"]) if snap.values.get("slots") else ShoppingSlots(),
                reply="当前会话没有待确认的挂起订单。",
                awaiting_confirmation=False,
            )

        decision = "APPROVED" if approved else "REJECTED"
        self.graph.update_state(config, {"approval_decision": decision})
        final_state = self.graph.invoke(None, config=config)
        return self._to_response(session_id, final_state)

    def chat(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
    ) -> ShoppingAgentResponse:
        with self._metrics_lock:
            self.metrics.total_turns += 1

        config = {"configurable": {"thread_id": session_id}}
        snap = self.graph.get_state(config)

        if "execute_checkout" in (snap.next or ()):
            stripped = message.strip()
            if APPROVE_RE.search(stripped):
                return self.confirm_checkout(session_id=session_id, approved=True)
            if REJECT_RE.search(stripped):
                return self.confirm_checkout(session_id=session_id, approved=False)
            self.graph.update_state(config, {"approval_decision": "CANCELLED_BY_NEW_TOPIC"})
            self.graph.invoke(None, config=config)

        turn_id = f"{session_id}:{uuid.uuid4().hex[:8]}"
        state = self.graph.invoke(
            {
                "user_id": user_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "message": message,
                "recommended_products": [],
                "compared_products": [],
                "awaiting_confirmation": False,
                "pending_approval": None,
                "approval_decision": None,
                "checkout_result": None,
                "tool_calls_used": [],
                "mcp_calls_used": [],
                "context_snapshot": {},
                "raw_observation_chars": 0,
                "loop_guard_triggered": False,
                "draft_reply": "",
                "final_reply": "",
                "trace_steps": [],
            },
            config=config,
        )
        self.loop_guard.clear_turn(turn_id)
        return self._to_response(session_id, state)