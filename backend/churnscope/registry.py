"""Tiny file-based model registry with real promote / rollback (one ACTIVE model at a time)."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from churnscope import get_logger, load_config, resolve

log = get_logger(__name__)


class Registry:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {"active": None, "runs": []}
        return json.loads(self.path.read_text())

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)  # atomic

    def register(self, run: dict, promote: bool | None = None) -> bool:
        """Add a run. promote=None -> auto: promote if there is no active model or it is not worse."""
        data = self._read()
        if any(r["run_id"] == run["run_id"] for r in data["runs"]):
            raise ValueError(f"Run already registered: {run['run_id']}")
        active = next((r for r in data["runs"] if r["run_id"] == data["active"]), None)
        if promote is None:
            promote = active is None or run["cv_roc_auc"] >= active["cv_roc_auc"]
        data["runs"].append({**run, "registered_at": datetime.now(timezone.utc).isoformat()})
        if promote:
            data["active"] = run["run_id"]
        self._write(data)
        log.info("Registered %s (%s)", run["run_id"], "ACTIVE" if promote else "candidate")
        return bool(promote)

    def promote(self, run_id: str) -> None:
        data = self._read()
        if run_id not in {r["run_id"] for r in data["runs"]}:
            raise KeyError(f"Unknown run: {run_id}")
        data["active"] = run_id
        self._write(data)

    def rollback(self) -> str:
        """Re-activate the run registered just before the active one."""
        data = self._read()
        ids = [r["run_id"] for r in data["runs"]]
        if data["active"] not in ids or ids.index(data["active"]) == 0:
            raise RuntimeError("Nothing to roll back to")
        data["active"] = ids[ids.index(data["active"]) - 1]
        self._write(data)
        return data["active"]

    def active(self) -> dict | None:
        data = self._read()
        return next((r for r in data["runs"] if r["run_id"] == data["active"]), None)

    def runs(self) -> list[dict]:
        return self._read()["runs"]


def main() -> None:
    ap = argparse.ArgumentParser(description="ChurnScope model registry")
    ap.add_argument("cmd", choices=["list", "promote", "rollback"])
    ap.add_argument("run_id", nargs="?")
    args = ap.parse_args()
    reg = Registry(resolve(load_config()["paths"]["registry"]))
    if args.cmd == "list":
        act = (reg.active() or {}).get("run_id")
        for r in reg.runs():
            print(("* " if r["run_id"] == act else "  ") + f"{r['run_id']}  {r['algorithm']}  "
                  f"cv_auc={r['cv_roc_auc']:.4f}  data={r['data_source']}")
    elif args.cmd == "promote":
        reg.promote(args.run_id)
    else:
        print("Active:", reg.rollback())


if __name__ == "__main__":
    main()
