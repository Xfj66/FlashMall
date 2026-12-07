import json
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Any

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def estimate_tokens(text: str) -> int:
    """确定性中英文混合 Token 估算器（无需外部 tiktoken 下载，单调贴近主流大模型分词）。"""
    if not text:
        return 0
    cjk_cnt = len(CJK_RE.findall(text))
    other_cnt = len(text) - cjk_cnt
    return max(1, int(math.ceil(cjk_cnt * 0.85 + other_cnt / 3.8)))


@dataclass
class ContextMetrics:
    total_assemblies: int = 0
    budget_compliant_assemblies: int = 0
    cross_category_isolations: int = 0
    turns_folded_to_summary: int = 0
    turns_trimmed_for_budget: int = 0
    cumulative_raw_tokens: int = 0
    cumulative_managed_tokens: int = 0

    @property
    def token_reduction_pct(self) -> float:
        if self.cumulative_raw_tokens <= 0:
            return 0.0
        saved = max(0, self.cumulative_raw_tokens - self.cumulative_managed_tokens)
        return round(saved / self.cumulative_raw_tokens * 100.0, 2)

    @property
    def budget_compliance_pct(self) -> float:
        if self.total_assemblies == 0:
            return 100.0
        return round(self.budget_compliant_assemblies / self.total_assemblies * 100.0, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_assemblies": self.total_assemblies,
            "budget_compliant_assemblies": self.budget_compliant_assemblies,
            "budget_compliance_pct": self.budget_compliance_pct,
            "cross_category_isolations": self.cross_category_isolations,
            "turns_folded_to_summary": self.turns_folded_to_summary,
            "turns_trimmed_for_budget": self.turns_trimmed_for_budget,
            "cumulative_raw_tokens": self.cumulative_raw_tokens,
            "cumulative_managed_tokens": self.cumulative_managed_tokens,
            "token_reduction_pct": self.token_reduction_pct,
        }


@dataclass
class _SessionContextMemory:
    active_category: str | None = None
    active_turns: list[dict[str, Any]] = field(default_factory=list)
    folded_summaries: list[str] = field(default_factory=list)
    archived_by_category: dict[str, list[str]] = field(default_factory=dict)
    raw_history_blobs: list[str] = field(default_factory=list)  # 仅用于量化对比“未治理基线”Token消耗


class ShoppingContextManager:
    """
    FlashMall 上下文工程治理器（Context Engineering）：
    - 分层组装（P0 系统与MCP目录 / P1 结构化槽位与审批态 / P2 最近2轮滑窗 / P3 历史折叠摘要）；
    - 硬 Token 预算控制（max_context_tokens）；
    - 跨品类上下文隔离（品类切换时归档旧品类商品卡片，杜绝 Context Rot）。
    """

    def __init__(
        self,
        *,
        max_context_tokens: int = 900,
        recent_window_turns: int = 2,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.recent_window_turns = recent_window_turns
        self.metrics = ContextMetrics()
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionContextMemory] = {}

    def _get_session(self, session_id: str) -> _SessionContextMemory:
        return self._sessions.setdefault(session_id, _SessionContextMemory())

    def isolate_on_category_switch(
        self,
        session_id: str,
        old_category: str | None,
        new_category: str | None,
    ) -> bool:
        """
        当用户显式切换选购品类时，将旧品类的活跃轮次与商品卡片归档压缩，
        清空当前活跃窗口，彻底防止旧品类上下文干扰新选品。
        """
        if not old_category or not new_category or old_category == new_category:
            return False

        with self._lock:
            sess = self._get_session(session_id)
            if sess.active_turns:
                archived_lines = [
                    f"[{old_category}] U:{t['user'][:24]} -> {t['intent']}({','.join(t.get('skus', []))})"
                    for t in sess.active_turns
                ]
                sess.archived_by_category.setdefault(old_category, []).extend(archived_lines)
                sess.folded_summaries.append(
                    f"[已归档品类:{old_category}] 历史探索 {len(sess.active_turns)} 轮（已隔离防干扰）"
                )
                sess.active_turns = []
            sess.active_category = new_category
            self.metrics.cross_category_isolations += 1
            return True

    def record_turn(
        self,
        *,
        session_id: str,
        category: str | None,
        intent: str,
        user_message: str,
        assistant_reply: str,
        compact_cards: list[dict[str, Any]],
        raw_observation_chars: int = 0,
    ) -> None:
        """记录本轮交互，超出滑动窗口的旧轮次自动折叠为单行摘要。"""
        with self._lock:
            sess = self._get_session(session_id)
            if category:
                sess.active_category = category

            skus = [str(c.get("sku", "")) for c in compact_cards if c.get("sku")]
            compact_snippet = [
                {"sku": c.get("sku"), "title": str(c.get("title", ""))[:22], "price": c.get("price_cents")}
                for c in compact_cards[:3]
            ]

            sess.active_turns.append(
                {
                    "category": category,
                    "intent": intent,
                    "user": user_message[:80],
                    "assistant": assistant_reply[:120],
                    "skus": skus,
                    "cards": compact_snippet,
                }
            )

            # 同步累积“朴素基线（无裁剪、无折叠、无隔离）”的原始文本体积用于对照评测
            raw_obs_pad = "x" * max(0, raw_observation_chars)
            sess.raw_history_blobs.append(
                f"USER: {user_message}\nASSISTANT: {assistant_reply}\nRAW_TOOL_OBS: {raw_obs_pad}"
            )

            # 滑动窗口折叠：超过 recent_window_turns 的早期轮次压缩为 1 行摘要入 P3
            while len(sess.active_turns) > self.recent_window_turns:
                old = sess.active_turns.pop(0)
                sku_txt = ",".join(old["skus"]) if old["skus"] else "none"
                sess.folded_summaries.append(
                    f"[{old['category'] or 'general'}] {old['intent']} | 需求:{old['user'][:24]} | 候选:{sku_txt}"
                )
                self.metrics.turns_folded_to_summary += 1

    def assemble_context(
        self,
        *,
        session_id: str,
        mcp_tool_index: str,
        slots: dict[str, Any],
        pending_approval: dict[str, Any] | None,
        current_message: str,
        full_mcp_schemas_chars: int = 1800,
    ) -> dict[str, Any]:
        """
        按 P0 -> P1 -> P2 -> P3 优先级在 max_context_tokens 内组装上下文，
        同时返回本轮治理后 Token 与朴素全量基线 Token 的精确对比快照。
        """
        with self._lock:
            sess = self._get_session(session_id)

            # P0: 固定核心（极简系统指令 + 动态发现的紧凑 MCP 工具索引）
            p0 = f"SYSTEM: FlashMall多轮导购Agent（遵循MCP工具与HITL审批）\nMCP_TOOLS: {mcp_tool_index}"

            # P1: 结构化工作态（当前有效槽位 + 挂起审批态）
            compact_slots = {k: v for k, v in slots.items() if v not in (None, [], "")}
            p1_parts = [f"ACTIVE_SLOTS: {json.dumps(compact_slots, ensure_ascii=False)}"]
            if pending_approval:
                p1_parts.append(
                    f"PENDING_HITL: key={pending_approval.get('idempotency_key')}, "
                    f"payable={pending_approval.get('payable_cents')}"
                )
            p1_parts.append(f"CURRENT_USER: {current_message}")
            p1 = "\n".join(p1_parts)

            used = estimate_tokens(p0) + estimate_tokens(p1)

            # P2: 近期滑动窗口（当前品类最近 <=2 轮精简对话与卡片）
            p2_items: list[str] = []
            trimmed = 0
            for t in reversed(sess.active_turns):
                line = f"U:{t['user']} | A:{t['assistant'][:70]} | CARDS:{json.dumps(t['cards'], ensure_ascii=False)}"
                tok = estimate_tokens(line)
                if used + tok <= self.max_context_tokens:
                    p2_items.insert(0, line)
                    used += tok
                else:
                    trimmed += 1

            # P3: 历史折叠摘要（优先保留最新摘要，超预算直接淘汰旧摘要）
            p3_items: list[str] = []
            for summ in reversed(sess.folded_summaries[-6:]):
                tok = estimate_tokens(summ)
                if used + tok <= self.max_context_tokens:
                    p3_items.insert(0, summ)
                    used += tok
                else:
                    trimmed += 1

            # 计算同期“朴素无治理基线”Token（完整 MCP JSON Schema + 未隔离/未折叠的全部历史与原始工具 JSON）
            naive_blob = (
                "S" * full_mcp_schemas_chars
                + "\n"
                + "\n".join(sess.raw_history_blobs)
                + f"\nUSER: {current_message}"
            )
            raw_baseline_tokens = max(used, estimate_tokens(naive_blob))
            compliant = used <= self.max_context_tokens

            self.metrics.total_assemblies += 1
            if compliant:
                self.metrics.budget_compliant_assemblies += 1
            self.metrics.turns_trimmed_for_budget += trimmed
            self.metrics.cumulative_raw_tokens += raw_baseline_tokens
            self.metrics.cumulative_managed_tokens += used

            active_categories = {t["category"] for t in sess.active_turns if t.get("category")}

            return {
                "budget_tokens": self.max_context_tokens,
                "managed_tokens": used,
                "raw_baseline_tokens": raw_baseline_tokens,
                "turn_reduction_pct": round(
                    max(0, raw_baseline_tokens - used) / max(1, raw_baseline_tokens) * 100.0, 2
                ),
                "budget_compliant": compliant,
                "active_window_turns": len(p2_items),
                "folded_summary_count": len(p3_items),
                "trimmed_count": trimmed,
                "isolated_categories": sorted(sess.archived_by_category.keys()),
                "active_window_categories": sorted(active_categories),
                "assembled_prompt": "\n---\n".join(
                    part for part in [p0, p1, "\n".join(p2_items), "\n".join(p3_items)] if part
                ),
            }