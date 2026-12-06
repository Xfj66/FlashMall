import threading

from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from src.db.database import DatabaseManager
from src.db.models import CartItem, Product
from src.trade.promotion_engine import (
    AddOnSuggestion,
    CartLineItem,
    PromotionEngine,
    PromotionQuote,
)


class CartSummary(BaseModel):
    user_id: str
    items: list[CartLineItem] = Field(default_factory=list)
    quote: PromotionQuote
    add_on_suggestions: list[AddOnSuggestion] = Field(default_factory=list)


class CartService:
    """用户购物车增删改查与实时最优优惠试算服务。"""

    def __init__(self, db: DatabaseManager, promotion_engine: PromotionEngine) -> None:
        self.db = db
        self.promo = promotion_engine
        self._lock = threading.Lock()

    def add_item(self, user_id: str, product_id: int, quantity: int = 1) -> CartSummary:
        if quantity <= 0:
            raise ValueError("加购数量必须大于 0")
        with self._lock:
            with self.db.get_session() as session:
                prod = session.get(Product, product_id)
                if prod is None or not prod.is_active:
                    raise ValueError(f"商品 {product_id} 不存在或已下架")
                existing = session.scalar(
                    select(CartItem).where(
                        CartItem.user_id == user_id, CartItem.product_id == product_id
                    )
                )
                if existing is None:
                    session.add(CartItem(user_id=user_id, product_id=product_id, quantity=quantity))
                else:
                    existing.quantity += quantity
                session.commit()
        return self.get_cart_summary(user_id)

    def update_quantity(self, user_id: str, product_id: int, quantity: int) -> CartSummary:
        with self._lock:
            with self.db.get_session() as session:
                existing = session.scalar(
                    select(CartItem).where(
                        CartItem.user_id == user_id, CartItem.product_id == product_id
                    )
                )
                if existing is not None:
                    if quantity <= 0:
                        session.delete(existing)
                    else:
                        existing.quantity = quantity
                    session.commit()
        return self.get_cart_summary(user_id)

    def clear_cart(self, user_id: str) -> None:
        with self._lock:
            with self.db.get_session() as session:
                session.execute(delete(CartItem).where(CartItem.user_id == user_id))
                session.commit()

    def get_cart_summary(self, user_id: str, *, include_add_ons: bool = True) -> CartSummary:
        with self.db.get_session() as session:
            rows = session.execute(
                select(CartItem, Product)
                .join(Product, CartItem.product_id == Product.id)
                .where(CartItem.user_id == user_id, Product.is_active.is_(True))
                .order_by(CartItem.id.asc())
            ).all()

        line_items = [
            CartLineItem(
                product_id=prod.id,
                sku=prod.sku,
                title=prod.title,
                category=prod.category,
                unit_price_cents=prod.price_cents,
                quantity=ci.quantity,
            )
            for ci, prod in rows
        ]
        quote = self.promo.calculate_best_quote(line_items)
        add_ons = self.promo.suggest_add_ons(line_items) if include_add_ons else []
        return CartSummary(
            user_id=user_id,
            items=line_items,
            quote=quote,
            add_on_suggestions=add_ons,
        )