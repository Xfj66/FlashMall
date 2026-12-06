import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

T = TypeVar("T")


@dataclass
class LoopGuardMetrics:
    total_tool_calls: int = 0
    executed_tool_calls: int = 0
    blocked_duplicate_calls: int = 0
    circuit_breaks: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "total_tool_calls": self.total_tool_calls,
            "executed_tool_calls": self.executed_tool_calls,
            "blocked_duplicate_calls": self.blocked_duplicate_calls,
            "circuit_breaks": self.circuit_breaks,
        }


@dataclass
class GuardedCallResult:
    allowed: bool
    reason: str  # OK / DUPLICATE_CALL_BLOCKED / CIRCUIT_BREAK_MAX_CALLS
    value: Any = None
    from_cache: bool = False


class ToolLoopGuard:
    """
    Agent 工具调用防死循环中间件：
    - 按单轮会话追踪工具签名 (tool_name + canonical_args_hash)；
    - 拦截同轮重复参数调用并命中缓存，超过单轮最大调用预算直接熔断。
    """

    def __init__(
        self,
        *,
        max_calls_per_turn: int = 6,
        max_identical_executions: int = 1,
    ) -> None:
        self.max_calls_per_turn = max_calls_per_turn
        self.max_identical_executions = max_identical_executions
        self.metrics = LoopGuardMetrics()
        self._lock = threading.Lock()
        self._turn_state: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _signature(tool_name: str, args: dict[str, Any]) -> str:
        raw = json.dumps({"tool": tool_name, "args": args}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def reset_turn(self, turn_id: str) -> None:
        with self._lock:
            self._turn_state[turn_id] = {
                "count": 0,
                "sig_counts": {},
                "sig_cache": {},
            }

    def clear_turn(self, turn_id: str) -> None:
        with self._lock:
            self._turn_state.pop(turn_id, None)

    def execute(
        self,
        turn_id: str,
        tool_name: str,
        args: dict[str, Any],
        fn: Callable[[], T],
    ) -> GuardedCallResult:
        sig = self._signature(tool_name, args)

        with self._lock:
            self.metrics.total_tool_calls += 1
            st = self._turn_state.setdefault(
                turn_id,
                {"count": 0, "sig_counts": {}, "sig_cache": {}},
            )

            # 1. 重复调用拦截：同一轮次相同工具+参数超过阈值直接阻断
            prev_execs = st["sig_counts"].get(sig, 0)
            if prev_execs >= self.max_identical_executions:
                self.metrics.blocked_duplicate_calls += 1
                return GuardedCallResult(
                    allowed=False,
                    reason="DUPLICATE_CALL_BLOCKED",
                    value=st["sig_cache"].get(sig),
                    from_cache=True,
                )

            # 2. 单轮总调用预算熔断
            if st["count"] >= self.max_calls_per_turn:
                self.metrics.circuit_breaks += 1
                return GuardedCallResult(
                    allowed=False,
                    reason="CIRCUIT_BREAK_MAX_CALLS",
                    value=None,
                    from_cache=False,
                )

            st["count"] += 1
            st["sig_counts"][sig] = prev_execs + 1
            self.metrics.executed_tool_calls += 1

        value = fn()
        with self._lock:
            st = self._turn_state.get(turn_id)
            if st is not None:
                st["sig_cache"][sig] = value
        return GuardedCallResult(allowed=True, reason="OK", value=value)