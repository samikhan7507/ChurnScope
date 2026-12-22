"""Minimal Prometheus text-format metrics (no dependency). Low-cardinality labels only."""
from __future__ import annotations

import threading
from collections import defaultdict


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self.gauges: dict[str, float] = {}
        self.help = {
            "churnscope_http_requests_total": "HTTP requests by method, route and status",
            "churnscope_http_request_seconds_sum": "Total time spent handling requests, by route",
            "churnscope_http_request_seconds_count": "Number of timed requests, by route",
            "churnscope_predictions_total": "Single predictions by risk tier",
            "churnscope_batch_rows_total": "Rows scored through batch upload",
            "churnscope_login_failures_total": "Failed sign-in attempts",
            "churnscope_model_loaded": "1 when a model is loaded and serving",
        }

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self.gauges[name] = value

    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            seen: set[str] = set()
            for (name, labels), val in sorted(self.counters.items()):
                if name not in seen:
                    lines += [f"# HELP {name} {self.help.get(name, name)}", f"# TYPE {name} counter"]
                    seen.add(name)
                lab = ",".join(f'{k}="{_esc(v)}"' for k, v in labels)
                lines.append(f"{name}{{{lab}}} {val:g}" if lab else f"{name} {val:g}")
            for name, val in sorted(self.gauges.items()):
                lines += [f"# HELP {name} {self.help.get(name, name)}", f"# TYPE {name} gauge", f"{name} {val:g}"]
        return "\n".join(lines) + "\n"
