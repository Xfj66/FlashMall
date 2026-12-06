import math
import time
import uuid

from src.db.database import DatabaseManager
from src.search.hybrid_search import HybridProductSearchEngine, ProductSearchFilter
from src.sync.outbox_relay import OutboxRelayWorker, ProductDetailCache

# (用户自然语言选品查询, 分面过滤条件, 期望命中的核心 SKU 集合)
#
# 评测设计：分面过滤在本消融中**留空**（不放 category/价格等硬约束），让全部 30 款商品
# 同台竞争。若带上分面过滤，gold 往往是唯一命中候选，各配置恒为 100%，无法体现排序差异。
# 这里用纯自然语言口语需求考验「关键词 BM25 / 同义词扩展 / 256d 语义向量 / 业务重排」
# 每一层的真实增益。
SEARCH_BENCHMARK: list[tuple[str, ProductSearchFilter, set[str]]] = [
    # —— 笔记本电脑 ——
    ("3000以内写代码续航强的轻薄本", ProductSearchFilter(), {"FM-LAP-003"}),
    ("32G大内存适合跑Docker写代码的笔记本", ProductSearchFilter(), {"FM-LAP-001"}),
    ("4000以内高性价比轻薄办公本", ProductSearchFilter(), {"FM-LAP-002"}),
    ("无风扇极致静音18小时续航的苹果电脑", ProductSearchFilter(), {"FM-LAP-004"}),
    ("带RTX4060独显能打3A游戏跑深度学习的游戏本", ProductSearchFilter(), {"FM-LAP-005"}),
    ("双内存插槽可扩展的3500价位程序员轻薄本", ProductSearchFilter(), {"FM-LAP-006"}),
    # —— 手机 ——
    ("小屏直屏徕卡拍照旗舰手机", ProductSearchFilter(), {"FM-PHN-001"}),
    ("2500以内6550大电池超长续航2K屏学生手机", ProductSearchFilter(), {"FM-PHN-002"}),
    ("拍4K120帧视频的钛金属苹果旗舰手机", ProductSearchFilter(), {"FM-PHN-003"}),
    ("16G大内存6400mAh电池玩手游高帧率的电竞手机", ProductSearchFilter(), {"FM-PHN-004"}),
    ("昆仑玻璃耐摔信号强支持卫星通信的鸿蒙旗舰", ProductSearchFilter(), {"FM-PHN-005"}),
    # —— 耳机音频 ——
    ("地铁通勤和图书馆隔音好的旗舰头戴降噪耳机", ProductSearchFilter(), {"FM-AUD-001"}),
    ("苹果生态多设备无缝切换的主动降噪入耳耳机", ProductSearchFilter(), {"FM-AUD-002"}),
    ("300以内学生党在图书馆自习隔音好的头戴耳机", ProductSearchFilter(), {"FM-AUD-003"}),
    ("500以内55dB深度降噪入耳蓝牙耳机", ProductSearchFilter(), {"FM-AUD-004"}),
    ("户外跑步骑行不入耳的防水骨传导运动耳机", ProductSearchFilter(), {"FM-AUD-005"}),
    # —— 键盘 ——
    ("支持Mac一键切换开源改键的静音茶轴无线键盘", ProductSearchFilter(), {"FM-KBD-001"}),
    ("带独立数字小键盘麻将音三模机械键盘", ProductSearchFilter(), {"FM-KBD-002"}),
    ("办公室极度安静剪刀脚多设备切换的罗技键盘", ProductSearchFilter(), {"FM-KBD-003"}),
    ("200以内宿舍熬夜敲代码不吵室友的静音机械键盘", ProductSearchFilter(), {"FM-KBD-004"}),
    # —— 显示器 ——
    ("支持Type-C 90W反向充电的27寸4K编程旗舰显示器", ProductSearchFilter(), {"FM-MON-001"}),
    ("1500以内可竖屏旋转看代码的4K性价比显示器", ProductSearchFilter(), {"FM-MON-002"}),
    ("千元内2K 180Hz高刷电竞外接屏", ProductSearchFilter(), {"FM-MON-003"}),
    ("给MacBook配的4K HDR摄影剪辑显示器", ProductSearchFilter(), {"FM-MON-004"}),
    # —— 充电与配件 ——
    ("能给笔记本满速快充且可上飞机的大功率充电宝", ProductSearchFilter(), {"FM-ACC-001"}),
    ("出差便携的氮化镓三口快充头", ProductSearchFilter(), {"FM-ACC-002"}),
    ("轻薄本接口不够用带网口和HDMI的扩展坞", ProductSearchFilter(), {"FM-ACC-003"}),
    ("MagSpeed电磁滚轮静音办公鼠标", ProductSearchFilter(), {"FM-ACC-004"}),
    ("轻量化30K传感器的无线电竞游戏鼠标", ProductSearchFilter(), {"FM-ACC-005"}),
    ("给笔记本扩容的2TB PCIe4固态硬盘", ProductSearchFilter(), {"FM-ACC-006"}),
    # —— 极短口语化选品（不含任何精确型号/规格词，纯考验语义泛化，最能拉开词面 vs 混合差距）——
    ("码农用的电脑", ProductSearchFilter(), {"FM-LAP-001"}),
    ("学生党便宜本子上网课", ProductSearchFilter(), {"FM-LAP-002"}),
    ("宿舍不吵的键盘", ProductSearchFilter(), {"FM-KBD-001"}),
    ("外接屏看代码", ProductSearchFilter(), {"FM-MON-002"}),
    ("跑步听的耳机", ProductSearchFilter(), {"FM-AUD-005"}),
    ("安静办公鼠标", ProductSearchFilter(), {"FM-ACC-004"}),
    ("扩容固态硬盘", ProductSearchFilter(), {"FM-ACC-006"}),
    ("给Mac配的显示器", ProductSearchFilter(), {"FM-MON-001"}),
    ("出差带的充电宝", ProductSearchFilter(), {"FM-ACC-001"}),
    ("接口不够用的东西", ProductSearchFilter(), {"FM-ACC-003"}),
]


def _ndcg_at_k(retrieved_skus: list[str], gold: set[str], k: int = 5) -> float:
    dcg = 0.0
    for idx, sku in enumerate(retrieved_skus[:k], start=1):
        if sku in gold:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _evaluate_config(
    engine: HybridProductSearchEngine,
    *,
    mode: str,
) -> dict[str, float]:
    """mode ∈ {baseline, synonym, hybrid_no_rerank, full_hybrid} 的分层消融评测。"""
    total = len(SEARCH_BENCHMARK)
    recall_sum = 0.0
    ndcg_sum = 0.0
    mrr_sum = 0.0

    for query, flt, gold in SEARCH_BENCHMARK:
        if mode == "baseline":          # 原始关键词 BM25（无同义词、无向量、无重排）
            syn, vec, rrk = False, False, False
        elif mode == "synonym":         # + 电商口语同义词扩展
            syn, vec, rrk = True, False, False
        elif mode == "hybrid":          # + 256d 语义向量（RRF 融合），暂不重排
            syn, vec, rrk = True, True, False
        else:                           # + 业务/词组覆盖重排（Full Hybrid）
            syn, vec, rrk = True, True, True

        resp = engine.search(
            query,
            filters=flt,
            top_k=5,
            enable_synonym_expansion=syn,
            enable_vector=vec,
            enable_business_rerank=rrk,
        )
        skus = [h.sku for h in resp.hits]
        recall_sum += len(set(skus) & gold) / len(gold)
        ndcg_sum += _ndcg_at_k(skus, gold, k=5)

        first_rank = next((i for i, s in enumerate(skus, start=1) if s in gold), None)
        if first_rank is not None:
            mrr_sum += 1.0 / first_rank

    return {
        "recall_at_5": round(recall_sum / total * 100, 2),
        "ndcg_at_5": round(ndcg_sum / total * 100, 2),
        "mrr_at_5": round(mrr_sum / total * 100, 2),
    }


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    return round(sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))], 2)


def main() -> None:
    bench_idx = f"flashmall_bench_{uuid.uuid4().hex[:6]}"
    db = DatabaseManager(prefer_sqlite_memory=True)
    prod_cnt, coupon_cnt = db.seed_catalog_and_coupons()

    engine = HybridProductSearchEngine(index_name=bench_idx)
    engine.sync_all_from_db(db)

    configs = [
        ("原始关键词 BM25（基线）", "baseline"),
        ("+ 电商口语同义词扩展", "synonym"),
        ("+ 256d 语义向量召回（RRF）", "hybrid"),
        ("+ 业务与词组覆盖重排（Full Hybrid）", "full"),
    ]
    results = {mode: _evaluate_config(engine, mode=mode) for _, mode in configs}

    # Outbox 30 次连续改价同步一致性与延迟压测
    cache = ProductDetailCache(prefer_local_fallback=True)
    relay = OutboxRelayWorker(db, engine, cache)
    sync_latencies: list[float] = []
    consistent_cnt = 0

    for pid in range(1, 31):
        new_price = 199900 + pid * 100
        cache.set(pid, {"product_id": pid, "price_cents": 999999})  # 模拟旧价缓存
        t0 = time.perf_counter()
        mut = relay.update_product_with_outbox(pid, price_cents=new_price)
        relay.relay_once(batch_size=10)
        sync_latencies.append((time.perf_counter() - t0) * 1000.0)

        es_doc = engine.get_indexed_document(pid)
        cache_val = cache.get(pid)
        if (
            es_doc is not None
            and es_doc["price_cents"] == new_price
            and es_doc["version"] == mut["version"]
            and cache_val is None
        ):
            consistent_cnt += 1

    sync_latencies.sort()

    # 清理临时压测 ES 索引
    if engine.es is not None:
        try:
            engine.es.indices.delete(index=bench_idx)
        except Exception:
            pass

    print(
        f"\n=== FlashMall 阶段一：混合分面检索 & Outbox 同步压测报告"
        f"（商品 {prod_cnt} 款 / 优惠券 {coupon_cnt} 张 | 模式: {engine.search_mode}）===\n"
    )
    print(f"检索消融（{len(SEARCH_BENCHMARK)} 条自然语言选品查询，不分面过滤、全 30 款同台竞争）：\n")
    print("| 检索配置 | Recall@5 | NDCG@5 | MRR@5 |")
    print("| :--- | :---: | :---: | :---: |")
    for label, mode in configs:
        r = results[mode]
        if mode == "full":
            print(f"| **{label}** | **{r['recall_at_5']:.2f}%** | **{r['ndcg_at_5']:.2f}%** | **{r['mrr_at_5']:.2f}%** |")
        else:
            print(f"| {label} | {r['recall_at_5']:.2f}% | {r['ndcg_at_5']:.2f}% | {r['mrr_at_5']:.2f}% |")

    base = results["baseline"]
    full = results["full"]
    print(
        f"\n相对关键词基线：Recall@5 **+{full['recall_at_5'] - base['recall_at_5']:.2f}%** | "
        f"NDCG@5 **+{full['ndcg_at_5'] - base['ndcg_at_5']:.2f}%** | "
        f"MRR@5 **+{full['mrr_at_5'] - base['mrr_at_5']:.2f}%**"
    )
    print(
        f"\nOutbox 事务发件箱同步验收（30 次改价 + 缓存失效）：一致率 **{consistent_cnt}/30 "
        f"({consistent_cnt / 30 * 100:.0f}%)** | "
        f"P50 **{_percentile(sync_latencies, 0.50)}ms** | P99 **{_percentile(sync_latencies, 0.99)}ms**"
    )


if __name__ == "__main__":
    main()