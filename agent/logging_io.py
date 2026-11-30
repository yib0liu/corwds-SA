"""Append-only JSONL stream logger (one file per stream per run, Narval quota-friendly)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import AgentIdentity, AgentSystemConfig


STREAM_NAMES = (
    "identity",
    "events",
    "decisions",
    "messages",
    "beliefs",
    "ledger",
    "realization",
    "state_snapshots",
    "compiled_requests",
)


class RunLogger:
    """Writes structured JSONL streams and a frozen run_manifest.json."""

    def __init__(self, log_dir: Path | None) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._handles: dict[str, Any] = {}
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            for name in STREAM_NAMES:
                self._handles[name] = (self.log_dir / f"{name}.jsonl").open("a", encoding="utf-8")

    def write(self, stream: str, record: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        fh = self._handles.get(stream)
        if fh is None:
            fh = (self.log_dir / f"{stream}.jsonl").open("a", encoding="utf-8")
            self._handles[stream] = fh
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()

    def write_manifest(
        self,
        *,
        config: AgentSystemConfig,
        identities: list[AgentIdentity],
        scenario_dir: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.log_dir is None:
            return
        for ident in identities:
            self.write("identity", ident.to_dict())
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scenario_dir": scenario_dir,
            "num_agents": len(identities),
            "config": asdict(config),
            **(extra or {}),
        }
        (self.log_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()
