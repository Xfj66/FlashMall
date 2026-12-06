from pydantic import BaseModel, Field


class ProductSearchRequest(BaseModel):
    query: str = Field(default="", examples=["3000以内写代码续航强的轻薄本"])
    category: str | None = None
    brand: str | None = None
    min_price_cents: int | None = Field(default=None, ge=0)
    max_price_cents: int | None = Field(default=None, ge=0)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    in_stock_only: bool = True
    sort_by: str = Field(default="relevance", pattern="^(relevance|price_asc|price_desc|sales_desc)$")
    top_k: int = Field(default=8, ge=1, le=30)


class ProductUpdateRequest(BaseModel):
    price_cents: int | None = Field(default=None, ge=1)
    stock: int | None = Field(default=None, ge=0)
    title: str | None = None
    is_active: bool | None = None


class CartAddRequest(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["buyer_01"])
    product_id: int = Field(..., ge=1)
    quantity: int = Field(default=1, ge=1, le=20)


class CartUpdateRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    product_id: int = Field(..., ge=1)
    quantity: int = Field(..., ge=0, le=20)


class CheckoutLinePayload(BaseModel):
    product_id: int = Field(..., ge=1)
    quantity: int = Field(default=1, ge=1, le=20)


class CheckoutPayload(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["buyer_01"])
    idempotency_key: str = Field(..., min_length=6, examples=["IDEM-BUYER01-DEMO"])
    items: list[CheckoutLinePayload] | None = None
    clear_user_cart: bool = True


class AgentChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["buyer_01"])
    session_id: str = Field(..., min_length=1, examples=["sess_demo_01"])
    message: str = Field(..., min_length=1, max_length=1000)


class AgentConfirmRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    approved: bool