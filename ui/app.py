import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8002").rstrip("/")

st.set_page_config(
    page_title="FlashMall 高可靠电商交易与多轮导购 Agent 平台",
    page_icon="🛍️",
    layout="wide",
)


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    r = httpx.get(f"{API_BASE_URL}{path}", params=params, timeout=8.0)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> Any:
    r = httpx.post(f"{API_BASE_URL}{path}", json=payload, params=params, timeout=20.0)
    r.raise_for_status()
    return r.json()


def api_patch(path: str, payload: dict[str, Any], params: dict[str, Any] | None = None) -> Any:
    r = httpx.patch(f"{API_BASE_URL}{path}", json=payload, params=params, timeout=10.0)
    r.raise_for_status()
    return r.json()


if "user_id" not in st.session_state:
    st.session_state.user_id = "buyer_demo_01"
if "session_id" not in st.session_state:
    st.session_state.session_id = f"fm_sess_{uuid.uuid4().hex[:6]}"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_approval" not in st.session_state:
    st.session_state.pending_approval = None
if "checkout_token" not in st.session_state:
    st.session_state.checkout_token = None

# ---------------- 左侧栏：系统健康与全链路监控 ----------------
with st.sidebar:
    st.title("🛍️ FlashMall 控制台")
    try:
        health = api_get("/health")
        st.success(
            f"后端在线｜商品 `{health['catalog_products']}` 款\n\n"
            f"DB: `{health['db_mode']}` ｜ ES: `{health['search_mode']}`\n\n"
            f"Redis: `{health['checkout_redis_mode']}`"
        )
    except Exception:
        st.error(f"无法连接后端 `{API_BASE_URL}`")
        st.stop()

    st.session_state.user_id = st.text_input("买家 User ID", value=st.session_state.user_id)
    st.session_state.session_id = st.text_input("导购 Session ID", value=st.session_state.session_id)

    if st.button("🆕 新建导购会话", use_container_width=True):
        st.session_state.session_id = f"fm_sess_{uuid.uuid4().hex[:6]}"
        st.session_state.chat_history = []
        st.session_state.pending_approval = None
        st.rerun()

    st.divider()
    st.subheader("实时工程指标")
    metrics = api_get("/api/v1/metrics")
    ob = metrics["outbox_relay"]
    ck = metrics["checkout"]
    ag = metrics["shopping_agent"]
    lg = metrics["loop_guard"]

    c1, c2 = st.columns(2)
    c1.metric("Outbox 已同步", ob["events_published"])
    c2.metric("幂等防重拦截", ck["idempotent_replays"])
    c1.metric("已建订单数", ck["orders_created"])
    c2.metric("HITL 拦截挂起", ag["hitl_interrupts_triggered"])
    c1.metric("工具防重拦截", lg["blocked_duplicate_calls"])
    c2.metric("乐观锁重试", ck["optimistic_lock_retries"])

# ---------------- 主标签页 ----------------
tab_guide, tab_search, tab_cart = st.tabs(
    ["🤖 多轮智能导购 & HITL 下单", "🔎 混合分面检索 & Outbox 改价同步", "🛒 购物车、最优用券与防重结算"]
)

# ---------- Tab 1: 多轮导购与 HITL 人工确认 ----------
with tab_guide:
    st.caption(
        "推荐演示链路：`推荐适合写代码的轻薄本` → `预算控制在3000以内，续航要强` → "
        "`把第一款加入购物车` → `直接帮我下单买荣耀 MagicBook X14`（触发下方人工确认卡片）"
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                m = msg["meta"]
                slots = m.get("slots") or {}
                st.caption(
                    f"意图: `{m.get('intent')}` ｜ 槽位: `cat={slots.get('category')}, "
                    f"brand={slots.get('brand')}, max_price={slots.get('max_price_cents')}` ｜ "
                    f"工具: `{', '.join(m.get('tool_calls_used') or []) or 'none'}`"
                )

    # 原生 HITL 人工确认审批卡片
    if st.session_state.pending_approval:
        pa = st.session_state.pending_approval
        with st.container(border=True):
            st.warning(
                f"🛡️ **Human-in-the-Loop 交易确认拦截**｜幂等令牌：`{pa['idempotency_key']}`\n\n"
                f"原价 ¥{pa['subtotal_cents']/100:.2f} ｜ 优惠 -¥{pa['discount_cents']/100:.2f} ｜ "
                f"**最终实付：¥{pa['payable_cents']/100:.2f}**（{pa['strategy_note']}）"
            )
            b_ok, b_no = st.columns(2)
            if b_ok.button("✅ 确认下单（恢复断点扣库存）", type="primary", use_container_width=True):
                res = api_post(
                    "/api/v1/agent/confirm",
                    {"session_id": st.session_state.session_id, "approved": True},
                )
                st.session_state.pending_approval = None
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": res["reply"], "meta": res}
                )
                st.rerun()
            if b_no.button("❌ 取消本次交易（零扣款）", use_container_width=True):
                res = api_post(
                    "/api/v1/agent/confirm",
                    {"session_id": st.session_state.session_id, "approved": False},
                )
                st.session_state.pending_approval = None
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": res["reply"], "meta": res}
                )
                st.rerun()

    if prompt := st.chat_input("输入选品需求、追问预算、比价、凑单或下单指令..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        res = api_post(
            "/api/v1/agent/chat",
            {
                "user_id": st.session_state.user_id,
                "session_id": st.session_state.session_id,
                "message": prompt,
            },
        )
        st.session_state.pending_approval = res.get("pending_approval") if res.get("awaiting_confirmation") else None
        st.session_state.chat_history.append(
            {"role": "assistant", "content": res["reply"], "meta": res}
        )
        st.rerun()

# ---------- Tab 2: 混合分面检索与 Outbox 改价 ----------
with tab_search:
    c_q, c_cat, c_max, c_sort = st.columns([3, 1.2, 1.2, 1.2])
    query_str = c_q.text_input("商品混合检索（支持口语同义词如“敲代码/隔音/一线连”）", value="写代码轻薄本")
    cat_opt = c_cat.selectbox("类目", ["全部", "laptop", "phone", "audio", "keyboard", "monitor", "accessory"])
    max_yuan = c_max.number_input("最高预算 (元, 0为不限)", min_value=0, max_value=20000, value=0, step=500)
    sort_opt = c_sort.selectbox("排序", ["relevance", "price_asc", "price_desc", "sales_desc"])

    search_res = api_post(
        "/api/v1/products/search",
        {
            "query": query_str,
            "category": None if cat_opt == "全部" else cat_opt,
            "max_price_cents": max_yuan * 100 if max_yuan > 0 else None,
            "sort_by": sort_opt,
            "top_k": 9,
        },
    )
    st.caption(
        f"引擎模式: `{search_res['search_mode']}` ｜ 同义词扩展: `{search_res['expanded_query']}` ｜ 命中 {search_res['total_hits']} 款"
    )

    for hit in search_res["hits"]:
        with st.container(border=True):
            left, right = st.columns([4, 1.3])
            with left:
                st.markdown(f"**#{hit['product_id']} {hit['title']}** (`{hit['sku']}`)")
                st.caption(
                    f"品牌: {hit['brand']} ｜ 类目: `{hit['category']}` ｜ "
                    f"标价: **¥{hit['price_cents']/100:.2f}** ｜ 库存: **{hit['stock']}** ｜ "
                    f"评分 ⭐{hit['rating']} ｜ 销量 {hit['sales_count']} ｜ 相关分 `{hit['final_score']}`"
                )
            with right:
                if st.button("🛒 加入购物车", key=f"add_{hit['product_id']}", use_container_width=True):
                    api_post(
                        "/api/v1/cart/items",
                        {"user_id": st.session_state.user_id, "product_id": hit["product_id"], "quantity": 1},
                    )
                    st.toast(f"已加购 {hit['sku']}")

    st.divider()
    st.subheader("运营改价演练（验证 DB + Outbox 原子写 → 自动同步 ES & 失效缓存）")
    with st.form("outbox_price_form"):
        f1, f2, f3 = st.columns(3)
        upd_pid = f1.number_input("商品 ID (1–30)", min_value=1, max_value=30, value=3)
        upd_price_yuan = f2.number_input("调整后价格 (元)", min_value=1, max_value=20000, value=2799)
        upd_stock = f3.number_input("调整后库存", min_value=0, max_value=999, value=58)
        if st.form_submit_button("💾 提交改价并同步 ES"):
            mut = api_patch(
                f"/api/v1/admin/products/{upd_pid}",
                {"price_cents": int(upd_price_yuan * 100), "stock": int(upd_stock)},
                params={"sync_immediately": True},
            )
            st.success(f"Outbox 同步完成！商品 #{mut['product_id']} 新版本 v{mut['version']}，新价 ¥{mut['price_cents']/100:.2f}")

# ---------- Tab 3: 购物车、最优用券与防重结算 ----------
with tab_cart:
    col_cart, col_orders = st.columns([3, 2])
    with col_cart:
        st.subheader("购物车实时最优用券与智能凑单")
        cart_data = api_get(f"/api/v1/cart/{st.session_state.user_id}")
        if not cart_data["items"]:
            st.info("购物车为空，请前往检索页或导购页加购商品。")
        else:
            for it in cart_data["items"]:
                st.write(f"- **{it['title']}** (`{it['sku']}`) × {it['quantity']} — 单价 ¥{it['unit_price_cents']/100:.2f}")
            q = cart_data["quote"]
            st.success(
                f"原价 ¥{q['subtotal_cents']/100:.2f} ｜ 最优立减 **-¥{q['discount_cents']/100:.2f}** ｜ "
                f"**实付 ¥{q['payable_cents']/100:.2f}**\n\n{q['strategy_note']}"
            )
            if cart_data["add_on_suggestions"]:
                st.markdown("**💡 智能凑单推荐：**")
                for sug in cart_data["add_on_suggestions"]:
                    flag = (
                        f"反而少付 ¥{abs(sug['net_extra_cost_cents'])/100:.2f}"
                        if sug["net_extra_cost_cents"] < 0
                        else f"净多付 ¥{sug['net_extra_cost_cents']/100:.2f}"
                    )
                    st.info(
                        f"加购 **《{sug['product_title']}》**（¥{sug['product_price_cents']/100:.2f}）"
                        f"触发【{sug['target_coupon_name']}】，凑单后实付 **¥{sug['new_payable_cents']/100:.2f}**（{flag}）"
                    )

            # 幂等令牌与连点防重演示
            if not st.session_state.checkout_token:
                tok_res = api_post("/api/v1/checkout/token", params={"user_id": st.session_state.user_id})
                st.session_state.checkout_token = tok_res["idempotency_key"]
            st.code(f"当前防重幂等令牌: {st.session_state.checkout_token}")

            b_pay, b_new_tok = st.columns(2)
            if b_pay.button("⚡ 提交结算（可连点测试防重）", type="primary", use_container_width=True):
                ck_res = api_post(
                    "/api/v1/checkout",
                    {
                        "user_id": st.session_state.user_id,
                        "idempotency_key": st.session_state.checkout_token,
                        "clear_user_cart": True,
                    },
                )
                if ck_res["replayed"]:
                    st.warning(f"幂等防重生效！返回原订单 `{ck_res['order_id']}`，未重复扣款。")
                elif ck_res["success"]:
                    st.success(f"建单成功！订单号 `{ck_res['order_id']}`，实付 ¥{ck_res['payable_cents']/100:.2f}")
                else:
                    st.error(ck_res["message"])
            if b_new_tok.button("🔄 刷新新幂等令牌", use_container_width=True):
                tok_res = api_post("/api/v1/checkout/token", params={"user_id": st.session_state.user_id})
                st.session_state.checkout_token = tok_res["idempotency_key"]
                st.rerun()

    with col_orders:
        st.subheader("历史订单记录")
        orders = api_get("/api/v1/orders", {"user_id": st.session_state.user_id, "limit": 10})
        if not orders:
            st.caption("暂无订单记录")
        for o in orders:
            with st.container(border=True):
                st.markdown(f"**`{o['id']}`** ｜ 实付 **¥{o['payable_cents']/100:.2f}**（省 ¥{o['discount_cents']/100:.2f}）")
                st.caption(f"幂等键: `{o['idempotency_key']}` ｜ 状态: `{o['status']}`")