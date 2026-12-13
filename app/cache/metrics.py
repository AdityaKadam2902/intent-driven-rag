"""
Thread-safe in-process cache telemetry for hit-rate and cost/LLM-savings proof.
"""
import threading
from dataclasses import dataclass, field


@dataclass
class CacheMetrics:
    l0_precheck_hits: int = 0
    l0_hits: int = 0
    l1_hits: int = 0
    misses: int = 0
    writes: int = 0
    bypasses: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record_hit(self, layer: str) -> None:
        with self._lock:
            if layer == "l0_precheck":
                self.l0_precheck_hits += 1
            elif layer == "l0":
                self.l0_hits += 1
            elif layer == "l1":
                self.l1_hits += 1

    def record_miss(self) -> None:
        with self._lock:
            self.misses += 1

    def record_write(self) -> None:
        with self._lock:
            self.writes += 1

    def record_bypass(self) -> None:
        with self._lock:
            self.bypasses += 1

    def snapshot(self) -> dict:
        with self._lock:
            total_hits = self.l0_precheck_hits + self.l0_hits + self.l1_hits
            total_lookups = total_hits + self.misses
            hit_rate = (total_hits / total_lookups) if total_lookups else 0.0
            # l0_precheck skips classify + embed + tag + synth (+ verify) -> >=4 calls
            # l0 skips embed + tag + synth -> 3 calls
            # l1 skips synth -> 1+ calls
            llm_calls_saved = (
                self.l0_precheck_hits * 4
                + self.l0_hits * 3
                + self.l1_hits * 1
            )
            return {
                "l0_precheck_hits": self.l0_precheck_hits,
                "l0_hits": self.l0_hits,
                "l1_hits": self.l1_hits,
                "misses": self.misses,
                "writes": self.writes,
                "bypasses": self.bypasses,
                "total_hits": total_hits,
                "total_lookups": total_lookups,
                "hit_rate": round(hit_rate, 4),
                "estimated_llm_calls_saved": llm_calls_saved,
            }

    def reset(self) -> None:
        with self._lock:
            self.l0_precheck_hits = 0
            self.l0_hits = 0
            self.l1_hits = 0
            self.misses = 0
            self.writes = 0
            self.bypasses = 0


_metrics = CacheMetrics()


def get_cache_metrics() -> CacheMetrics:
    return _metrics
