from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from src.db.database import DatabaseManager
from src.db.models import Coupon, Product


class CartLineItem(BaseModel):
    product_id: int
    sku: str = ""
    title: str
    category: str
    unit_price_cents: int
    quantity: int


class AppliedCouponDetail(BaseModel):
    code: str
    name: str
    coupon_type: str
    stack_group: str
    discount_cents: int


class PromotionQuote(BaseModel):
    subtotal_cents: int
    discount_cents: int
    payable_cents: int
    applied_coupons: list[AppliedCouponDetail] = Field(default_factory=list)
    strategy_note: str = ""


class AddOnSuggestion(BaseModel):
    target_coupon_code: str
    target_coupon_name: str
    gap_cents: int
    product_id: int
    sku: str
    product_title: str
    product_price_cents: int
    new_payable_cents: int
    net_extra_cost_cents: int  # 负数表示“凑单后实付反而更便宜”
    extra_discount_cents: int


class PromotionEngine:
    """
    电商组合优惠最优求解引擎（平行门槛 + 同组互斥/跨组叠加 + 排他券全局比选 + 智能凑单）。
    """

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def load_active_coupons(self) -> list[Coupon]:
        with self.db.get_session() as session:
            return list(
                session.scalars(select(Coupon).where(Coupon.is_active.is_(True)).order_by(Coupon.id)).all()
            )

    @staticmethod
    def _single_coupon_discount(
        coupon: Coupon,
        subtotal_cents: int,
        category_subtotals: dict[str, int],
    ) -> int:
        """计算单张优惠券在当前购物车下的实际可抵扣金额（不满足门槛返回 0）。"""
        if coupon.coupon_type == "FULL_REDUCE":
            if subtotal_cents >= coupon.min_spend_cents:
                return coupon.discount_cents
            return 0

        if coupon.coupon_type == "CATEGORY_REDUCE":
            cat_total = category_subtotals.get(coupon.target_category or "", 0)
            if cat_total >= coupon.min_spend_cents:
                return min(coupon.discount_cents, cat_total)
            return 0

        if coupon.coupon_type == "PERCENT_OFF":
            if subtotal_cents >= coupon.min_spend_cents:
                raw_disc = int(round(subtotal_cents * (1.0 - coupon.discount_rate)))
                if coupon.max_discount_cents > 0:
                    return min(raw_disc, coupon.max_discount_cents)
                return raw_disc
            return 0

        return 0

    def calculate_best_quote(
        self,
        items: list[CartLineItem],
        *,
        coupons: list[Coupon] | None = None,
    ) -> PromotionQuote:
        """在所有合法优惠组合中求解全局最大折扣方案。"""
        subtotal = sum(i.unit_price_cents * i.quantity for i in items)
        if subtotal <= 0:
            return PromotionQuote(
                subtotal_cents=0,
                discount_cents=0,
                payable_cents=0,
                strategy_note="购物车为空",
            )

        cat_subtotals: dict[str, int] = defaultdict(int)
        for item in items:
            cat_subtotals[item.category] += item.unit_price_cents * item.quantity

        active_coupons = coupons if coupons is not None else self.load_active_coupons()

        # 方案 A：可叠加券按 stack_group 分组，每组选最大优惠券后跨组叠加
        best_by_group: dict[str, tuple[Coupon, int]] = {}
        exclusive_candidates: list[tuple[Coupon, int]] = []

        for c in active_coupons:
            disc = self._single_coupon_discount(c, subtotal, cat_subtotals)
            if disc <= 0:
                continue
            if c.stackable:
                prev = best_by_group.get(c.stack_group)
                if prev is None or disc > prev[1]:
                    best_by_group[c.stack_group] = (c, disc)
            else:
                exclusive_candidates.append((c, disc))

        stacked_list = [
            AppliedCouponDetail(
                code=c.code,
                name=c.name,
                coupon_type=c.coupon_type,
                stack_group=c.stack_group,
                discount_cents=disc,
            )
            for c, disc in best_by_group.values()
        ]
        stacked_discount = min(subtotal, sum(d.discount_cents for d in stacked_list))

        # 方案 B：排他券独立比选（如 VIP 92 折不可叠加）
        best_exclusive_detail: AppliedCouponDetail | None = None
        best_exclusive_discount = 0
        for c, disc in exclusive_candidates:
            capped = min(subtotal, disc)
            if capped > best_exclusive_discount:
                best_exclusive_discount = capped
                best_exclusive_detail = AppliedCouponDetail(
                    code=c.code,
                    name=c.name,
                    coupon_type=c.coupon_type,
                    stack_group=c.stack_group,
                    discount_cents=capped,
                )

        # 全局取最优（同等优惠优先张数更少）
        if best_exclusive_detail is not None and (
            best_exclusive_discount > stacked_discount
            or (best_exclusive_discount == stacked_discount and len(stacked_list) > 1)
        ):
            chosen = [best_exclusive_detail]
            final_disc = best_exclusive_discount
            note = f"排他折扣券更优：使用 {best_exclusive_detail.name} 立省 ¥{final_disc / 100:.2f}"
        elif stacked_list:
            stacked_list.sort(key=lambda x: x.discount_cents, reverse=True)
            chosen = stacked_list
            final_disc = stacked_discount
            names = " + ".join(c.name for c in chosen)
            note = f"最优叠加组合：{names}，合计立省 ¥{final_disc / 100:.2f}"
        else:
            chosen = []
            final_disc = 0
            note = "当前金额暂未满足任何优惠券门槛"

        return PromotionQuote(
            subtotal_cents=subtotal,
            discount_cents=final_disc,
            payable_cents=max(0, subtotal - final_disc),
            applied_coupons=chosen,
            strategy_note=note,
        )

    def suggest_add_ons(
        self,
        items: list[CartLineItem],
        *,
        max_gap_cents: int = 50000,
        limit: int = 3,
    ) -> list[AddOnSuggestion]:
        """
        智能凑单测算：寻找差额在 max_gap_cents 内的更高档满减券，
        挑选在售凑单品并模拟加购后的实付金额，优先推荐“越凑越便宜”或净增成本最低的方案。
        """
        if not items:
            return []

        base_quote = self.calculate_best_quote(items)
        active_coupons = self.load_active_coupons()

        subtotal = base_quote.subtotal_cents
        cat_subtotals: dict[str, int] = defaultdict(int)
        existing_pids = {i.product_id for i in items}
        for i in items:
            cat_subtotals[i.category] += i.unit_price_cents * i.quantity

        # 找出尚未达标但差额较小的阶梯满减券
        near_miss: list[tuple[Coupon, int]] = []
        for c in active_coupons:
            if c.coupon_type == "FULL_REDUCE" and subtotal < c.min_spend_cents:
                gap = c.min_spend_cents - subtotal
                if 0 < gap <= max_gap_cents:
                    near_miss.append((c, gap))
            elif c.coupon_type == "CATEGORY_REDUCE" and c.target_category:
                cur_cat = cat_subtotals.get(c.target_category, 0)
                if 0 < cur_cat < c.min_spend_cents:
                    gap = c.min_spend_cents - cur_cat
                    if 0 < gap <= max_gap_cents:
                        near_miss.append((c, gap))

        if not near_miss:
            return []

        with self.db.get_session() as session:
            candidates = list(
                session.scalars(
                    select(Product)
                    .where(Product.is_active.is_(True), Product.stock > 0)
                    .order_by(Product.price_cents.asc())
                ).all()
            )

        suggestions: list[AddOnSuggestion] = []
        seen_pairs: set[tuple[str, int]] = set()

        for coupon, gap in near_miss:
            # 筛选能一次性补足差额且价格不过高的商品
            matched_prods = [
                p
                for p in candidates
                if p.price_cents >= gap
                and p.price_cents <= gap + 30000
                and p.id not in existing_pids
                and (coupon.target_category is None or p.category == coupon.target_category)
            ][:3]

            for prod in matched_prods:
                if (coupon.code, prod.id) in seen_pairs:
                    continue
                seen_pairs.add((coupon.code, prod.id))

                sim_items = [
                    *items,
                    CartLineItem(
                        product_id=prod.id,
                        sku=prod.sku,
                        title=prod.title,
                        category=prod.category,
                        unit_price_cents=prod.price_cents,
                        quantity=1,
                    ),
                ]
                sim_quote = self.calculate_best_quote(sim_items, coupons=active_coupons)
                extra_disc = sim_quote.discount_cents - base_quote.discount_cents
                if extra_disc <= 0:
                    continue

                suggestions.append(
                    AddOnSuggestion(
                        target_coupon_code=coupon.code,
                        target_coupon_name=coupon.name,
                        gap_cents=gap,
                        product_id=prod.id,
                        sku=prod.sku,
                        product_title=prod.title,
                        product_price_cents=prod.price_cents,
                        new_payable_cents=sim_quote.payable_cents,
                        net_extra_cost_cents=sim_quote.payable_cents - base_quote.payable_cents,
                        extra_discount_cents=extra_disc,
                    )
                )

        suggestions.sort(key=lambda s: (s.net_extra_cost_cents, -s.extra_discount_cents))
        return suggestions[:limit]