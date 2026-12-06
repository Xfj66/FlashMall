import contextlib
import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import redis
from pydantic import BaseModel, Field
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import CartItem, Coupon, Order, OrderItem, OutboxEvent, Product
from src.search.hybrid_search import DeterministicProductEmbedder, product_to_index_doc
from src.trade.promotion_engine import AppliedCouponDetail, CartLineItem, PromotionEngine


class CheckoutRequestItem(BaseModel):
    product_id: int
    quantity: int = Field(default=1, ge=1)


class CheckoutResult(BaseModel):
    success: bool
    code: str  # CREATED / IDEMPOTENT_REPLAY / OUT_OF_STOCK / EMPTY_CART / PRODUCT_NOT_FOUND / CONFLICT_RETRY_EXHAUSTED
    message: str
    replayed: bool = False
    idempotency_key: str
    order_id: str | None = None
    subtotal_cents: int = 0
    discount_cents: int = 0
    payable_cents: int = 0
    applied_coupons: list[AppliedCouponDetail] = Field(default_factory=list)


@dataclass
class CheckoutMetrics:
    total_requests: int = 0
    orders_created: int = 0
    idempotent_replays: int = 0
    out_of_stock_rejected: int = 0
    optimistic_lock_retries: int = 0
    outbox_events_written: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "total_requests": self.total_requests,
            "orders_created": self.orders_created,
            "idempotent_replays": self.idempotent_replays,
            "out_of_stock_rejected": self.out_of_stock_rejected,
            "optimistic_lock_retries": self.optimistic_lock_retries,
            "outbox_events_written": self.outbox_events_written,
        }


class CheckoutService:
    """
    高可靠电商下单引擎：
    - 防重双防线：Redis Idempotency Token (SET NX EX) + DB UNIQUE(idempotency_key)；
    - 并发防超卖：Product.version 乐观锁 CAS 重试 + 按 product_id 升序更新防死锁；
    - 事务一致性：下单扣库存与写 OutboxEvent 在同一事务内提交，驱动 ES 与缓存最终一致。
    """

    def __init__(
        self,
        db: DatabaseManager,
        promotion_engine: PromotionEngine,
        settings: Settings | None = None,
        *,
        redis_client: redis.Redis | None = None,
        prefer_local_fallback: bool = False,
        max_optimistic_retries: int = 5,
    ) -> None:
        self.db = db
        self.promo = promotion_engine
        self.settings = settings or get_settings()
        self.max_optimistic_retries = max_optimistic_retries
        self._embedder = DeterministicProductEmbedder(dim=self.settings.vector_dim)

        self.redis, self.redis_mode = self._init_redis(
            redis_client=redis_client,
            prefer_fallback=prefer_local_fallback,
        )
        # 离线 Redis 降级幂等状态表：key -> (json_str, expire_ts)
        self._idem_lock = threading.Lock()
        self._local_idem: dict[str, tuple[str, float]] = {}

        # SQLite :memory: 使用 StaticPool 单连接，需串行化 DB 事务避免底层连接竞态；PostgreSQL 原生并发无需加锁
        self._sqlite_tx_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self.metrics = CheckoutMetrics()

    def _init_redis(
        self,
        *,
        redis_client: redis.Redis | None,
        prefer_fallback: bool,
    ) -> tuple[redis.Redis | None, str]:
        if redis_client is not None:
            return redis_client, "custom"
        if not prefer_fallback:
            try:
                client = redis.Redis.from_url(
                    self.settings.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=2.0,
                )
                client.ping()
                return client, "redis_server"
            except Exception:
                pass
        return None, "memory_fallback"

    def _db_tx_guard(self):
        if self.db.db_mode == "sqlite_memory":
            return self._sqlite_tx_lock
        return contextlib.nullcontext()

    @staticmethod
    def _idem_key(token: str) -> str:
        return f"flashmall:idem:{token}"

    def issue_idempotency_token(self, user_id: str) -> str:
        """为结算页签发一次性防重令牌。"""
        return f"IDEM-{user_id}-{uuid.uuid4().hex[:12].upper()}"

    def _acquire_idem_slot(self, token: str) -> tuple[bool, dict[str, Any] | None]:
        """尝试抢占幂等占位符；若已被占用则返回已有状态。"""
        key = self._idem_key(token)
        placeholder = json.dumps({"status": "PROCESSING"})
        ttl = self.settings.idempotency_ttl_sec

        if self.redis is not None:
            acquired = bool(self.redis.set(key, placeholder, nx=True, ex=ttl))
            if acquired:
                return True, None
            raw = self.redis.get(key)
            return False, json.loads(raw) if raw else {"status": "PROCESSING"}

        now = time.monotonic()
        with self._idem_lock:
            existing = self._local_idem.get(key)
            if existing is not None and existing[1] > now:
                return False, json.loads(existing[0])
            self._local_idem[key] = (placeholder, now + ttl)
            return True, None

    def _read_idem_slot(self, token: str) -> dict[str, Any] | None:
        key = self._idem_key(token)
        if self.redis is not None:
            raw = self.redis.get(key)
            return json.loads(raw) if raw else None
        now = time.monotonic()
        with self._idem_lock:
            existing = self._local_idem.get(key)
            if existing is None or existing[1] <= now:
                return None
            return json.loads(existing[0])

    def _complete_idem_slot(self, token: str, result: CheckoutResult) -> None:
        key = self._idem_key(token)
        payload = json.dumps(
            {"status": "COMPLETED", "result": result.model_dump()},
            ensure_ascii=False,
        )
        ttl = self.settings.idempotency_ttl_sec
        if self.redis is not None:
            self.redis.set(key, payload, ex=ttl)
            return
        with self._idem_lock:
            self._local_idem[key] = (payload, time.monotonic() + ttl)

    def _release_idem_slot(self, token: str) -> None:
        key = self._idem_key(token)
        if self.redis is not None:
            try:
                self.redis.delete(key)
            except Exception:
                pass
            return
        with self._idem_lock:
            self._local_idem.pop(key, None)

    def _load_existing_order_as_replay(self, token: str) -> CheckoutResult | None:
        with self._db_tx_guard():
            with self.db.get_session() as session:
                order = session.scalar(select(Order).where(Order.idempotency_key == token))
                if order is None:
                    return None
                coupons = [
                    AppliedCouponDetail(**c)
                    for c in json.loads(order.applied_coupons_json or "[]")
                ]
                return CheckoutResult(
                    success=True,
                    code="IDEMPOTENT_REPLAY",
                    message="检测到重复提交，已幂等返回原订单结果（未重复扣款）",
                    replayed=True,
                    idempotency_key=token,
                    order_id=order.id,
                    subtotal_cents=order.subtotal_cents,
                    discount_cents=order.discount_cents,
                    payable_cents=order.payable_cents,
                    applied_coupons=coupons,
                )

    def checkout(
        self,
        *,
        user_id: str,
        idempotency_key: str,
        items: list[CheckoutRequestItem] | None = None,
        clear_user_cart: bool = False,
        before_optimistic_update_hook: Callable[[int, int], None] | None = None,
    ) -> CheckoutResult:
        """
        执行高可靠幂等下单：
        - 若 items 为 None，自动读取 user_id 当前购物车明细并在下单成功后同事务清空购物车；
        - before_optimistic_update_hook 仅用于单测模拟并发版本号冲突，验证乐观锁自动重试。
        """
        with self._metrics_lock:
            self.metrics.total_requests += 1

        # 1. 第一道防重防线：Redis 幂等占位符抢占
        acquired, existing_slot = self._acquire_idem_slot(idempotency_key)
        if not acquired:
            # 并发重复请求短暂等待首请求完成并重放同一份结果
            deadline = time.monotonic() + 2.0
            slot = existing_slot
            while slot is not None and slot.get("status") == "PROCESSING" and time.monotonic() < deadline:
                time.sleep(0.01)
                slot = self._read_idem_slot(idempotency_key)

            if slot is not None and slot.get("status") == "COMPLETED":
                cached = CheckoutResult(**slot["result"])
                cached.replayed = True
                cached.code = "IDEMPOTENT_REPLAY"
                cached.message = "检测到重复提交，已幂等返回原订单结果（未重复扣款）"
                with self._metrics_lock:
                    self.metrics.idempotent_replays += 1
                return cached

            # 兜底查 DB 唯一键
            db_replay = self._load_existing_order_as_replay(idempotency_key)
            if db_replay is not None:
                self._complete_idem_slot(idempotency_key, db_replay)
                with self._metrics_lock:
                    self.metrics.idempotent_replays += 1
                return db_replay

            # 若前一次请求失败释放了锁，允许重新尝试
            return CheckoutResult(
                success=False,
                code="DUPLICATE_IN_PROGRESS",
                message="相同幂等令牌的订单正在处理中，请稍候重试",
                idempotency_key=idempotency_key,
            )

        # 2. 第二道防重防线（先检查 DB 是否已存在历史同令牌订单，防范 Redis 宕机/过期后重试）
        db_existing = self._load_existing_order_as_replay(idempotency_key)
        if db_existing is not None:
            self._complete_idem_slot(idempotency_key, db_existing)
            with self._metrics_lock:
                self.metrics.idempotent_replays += 1
            return db_existing

        # 3. 乐观锁重试主循环：查最新版本号 -> 试算最优优惠 -> CAS 扣减库存 -> 写订单+Outbox
        try:
            for attempt in range(1, self.max_optimistic_retries + 1):
                # 按需在锁外触发单测钩子模拟版本冲突
                try:
                    with self._db_tx_guard():
                        with self.db.get_session() as session:
                            req_items: list[tuple[int, int]] = []
                            if items is not None:
                                merged_qty: dict[int, int] = {}
                                for it in items:
                                    merged_qty[it.product_id] = merged_qty.get(it.product_id, 0) + it.quantity
                                # 按 product_id 升序处理，彻底消除多商品并发加锁死锁
                                req_items = sorted(merged_qty.items(), key=lambda x: x[0])
                            else:
                                cart_rows = session.scalars(
                                    select(CartItem)
                                    .where(CartItem.user_id == user_id)
                                    .order_by(CartItem.product_id.asc())
                                ).all()
                                req_items = [(r.product_id, r.quantity) for r in cart_rows]

                            if not req_items:
                                self._release_idem_slot(idempotency_key)
                                return CheckoutResult(
                                    success=False,
                                    code="EMPTY_CART",
                                    message="结算商品列表为空，请先选择商品",
                                    idempotency_key=idempotency_key,
                                )

                            # 3.1 读取商品当前快照与 version
                            prod_snapshots: list[tuple[Product, int, int]] = []
                            line_items: list[CartLineItem] = []
                            for pid, qty in req_items:
                                prod = session.get(Product, pid)
                                if prod is None or not prod.is_active:
                                    self._release_idem_slot(idempotency_key)
                                    return CheckoutResult(
                                        success=False,
                                        code="PRODUCT_NOT_FOUND",
                                        message=f"商品 {pid} 不存在或已下架",
                                        idempotency_key=idempotency_key,
                                    )
                                if prod.stock < qty:
                                    self._release_idem_slot(idempotency_key)
                                    with self._metrics_lock:
                                        self.metrics.out_of_stock_rejected += 1
                                    return CheckoutResult(
                                        success=False,
                                        code="OUT_OF_STOCK",
                                        message=f"商品《{prod.title}》库存不足（当前余量 {prod.stock}，需 {qty}）",
                                        idempotency_key=idempotency_key,
                                    )
                                prod_snapshots.append((prod, qty, prod.version))
                                line_items.append(
                                    CartLineItem(
                                        product_id=prod.id,
                                        sku=prod.sku,
                                        title=prod.title,
                                        category=prod.category,
                                        unit_price_cents=prod.price_cents,
                                        quantity=qty,
                                    )
                                )

                            # 供单测在读取 version 后、CAS 更新前制造一次并发版本递增冲突
                            if before_optimistic_update_hook is not None:
                                before_optimistic_update_hook(prod_snapshots[0][0].id, attempt)

                            # 3.2 实时求解最优优惠组合（读取当前有效券）
                            active_coupons = list(
                                session.scalars(select(Coupon).where(Coupon.is_active.is_(True))).all()
                            )
                            quote = self.promo.calculate_best_quote(line_items, coupons=active_coupons)

                            # 3.3 乐观锁 CAS 逐项扣减库存并递增 version
                            version_conflict = False
                            for prod, qty, expected_ver in prod_snapshots:
                                upd = (
                                    update(Product)
                                    .where(
                                        Product.id == prod.id,
                                        Product.version == expected_ver,
                                        Product.stock >= qty,
                                        Product.is_active.is_(True),
                                    )
                                    .values(
                                        stock=Product.stock - qty,
                                        sales_count=Product.sales_count + qty,
                                        version=Product.version + 1,
                                    )
                                )
                                res = session.execute(upd)
                                if res.rowcount == 0:
                                    version_conflict = True
                                    break

                            if version_conflict:
                                session.rollback()
                                with self._metrics_lock:
                                    self.metrics.optimistic_lock_retries += 1
                                continue

                            # 3.4 写入订单主表、订单明细、同事务清空购物车与写 Outbox 事件
                            order_id = f"FM-{uuid.uuid4().hex[:12].upper()}"
                            order = Order(
                                id=order_id,
                                idempotency_key=idempotency_key,
                                user_id=user_id,
                                subtotal_cents=quote.subtotal_cents,
                                discount_cents=quote.discount_cents,
                                payable_cents=quote.payable_cents,
                                applied_coupons_json=json.dumps(
                                    [c.model_dump() for c in quote.applied_coupons],
                                    ensure_ascii=False,
                                ),
                                status="CREATED",
                            )
                            session.add(order)
                            for li in line_items:
                                session.add(
                                    OrderItem(
                                        order_id=order_id,
                                        product_id=li.product_id,
                                        title_snapshot=li.title,
                                        unit_price_cents=li.unit_price_cents,
                                        quantity=li.quantity,
                                    )
                                )

                            if clear_user_cart or items is None:
                                session.execute(delete(CartItem).where(CartItem.user_id == user_id))

                            # 同事务为每款扣减库存的商品写入 OutboxEvent，确保 ES/缓存库存最终一致
                            outbox_added = 0
                            for prod, _qty, _ver in prod_snapshots:
                                session.refresh(prod)
                                doc = product_to_index_doc(prod, self._embedder)
                                compact = {k: v for k, v in doc.items() if k != "embedding"}
                                session.add(
                                    OutboxEvent(
                                        aggregate_type="product",
                                        aggregate_id=str(prod.id),
                                        event_type="PRODUCT_UPSERTED",
                                        payload_json=json.dumps(compact, ensure_ascii=False),
                                        status="PENDING",
                                    )
                                )
                                outbox_added += 1

                            session.commit()

                            result = CheckoutResult(
                                success=True,
                                code="CREATED",
                                message=f"下单成功（{quote.strategy_note}）",
                                replayed=False,
                                idempotency_key=idempotency_key,
                                order_id=order_id,
                                subtotal_cents=quote.subtotal_cents,
                                discount_cents=quote.discount_cents,
                                payable_cents=quote.payable_cents,
                                applied_coupons=quote.applied_coupons,
                            )
                            self._complete_idem_slot(idempotency_key, result)
                            with self._metrics_lock:
                                self.metrics.orders_created += 1
                                self.metrics.outbox_events_written += outbox_added
                            return result

                except IntegrityError:
                    # DB 唯一约束兜底捕获并发重复下单
                    replay = self._load_existing_order_as_replay(idempotency_key)
                    if replay is not None:
                        self._complete_idem_slot(idempotency_key, replay)
                        with self._metrics_lock:
                            self.metrics.idempotent_replays += 1
                        return replay
                    raise

            self._release_idem_slot(idempotency_key)
            return CheckoutResult(
                success=False,
                code="CONFLICT_RETRY_EXHAUSTED",
                message="当前抢购并发冲突过高，请重试结算",
                idempotency_key=idempotency_key,
            )
        except Exception:
            self._release_idem_slot(idempotency_key)
            raise