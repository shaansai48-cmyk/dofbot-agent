"""
End-to-End Multi-Agent Pipeline Tracer (Arrival -> L1..L4 Stages -> Leaving).
Thread-safe JSONL audit logger that works completely standalone (and remains API-compatible
with Gemina's `PipelineTracer`).
"""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
import uuid


class PipelineTracer:
    """Tracks every robotics command or perception cycle stage-by-stage with JSONL persistence."""

    _file_locks_guard = threading.Lock()
    _file_locks: dict[str, threading.Lock] = {}

    @classmethod
    def _lock_for_path(cls, path: str) -> threading.Lock:
        abs_path = os.path.abspath(path)
        with cls._file_locks_guard:
            if abs_path not in cls._file_locks:
                cls._file_locks[abs_path] = threading.Lock()
            return cls._file_locks[abs_path]

    def __init__(
        self,
        flow: str,
        source: str,
        prefix: str = "dofbot",
        trace_file_path: Optional[str] = None,
        quiet: Optional[bool] = None,
    ):
        now = datetime.now(timezone.utc).astimezone()
        self.trace_id = f"{prefix}-{now.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.flow = flow
        self.source = source
        disable_disk = (
            os.environ.get("DOFBOT_DISABLE_TRACE_FILE") == "1"
            or os.environ.get("GEMINA_DISABLE_TRACE_FILE") == "1"
        )
        self.trace_file_path = None if (disable_disk or not trace_file_path) else str(trace_file_path)
        self.quiet = (
            quiet
            if quiet is not None
            else (os.environ.get("DOFBOT_QUIET_TRACE", "0") == "1")
        )
        self.arrival_ts = now.isoformat(timespec="milliseconds")
        self.start_perf = time.perf_counter()
        self.last_stage_perf = self.start_perf
        self.leaving_ts: Optional[str] = None
        self.final_status: str = "IN_PROGRESS"
        self.stages: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._completed = False

    def add_stage(
        self,
        stage: str,
        status: str = "OK",
        input_data: Any = None,
        transformation: str = "",
        output_data: Any = None,
        duration_ms: Optional[float] = None,
    ) -> None:
        with self._lock:
            now_perf = time.perf_counter()
            dur = round((now_perf - self.last_stage_perf) * 1000.0, 2) if duration_ms is None else round(float(duration_ms), 2)
            self.last_stage_perf = now_perf
            seq = len(self.stages) + 1
            entry = {
                "seq": seq,
                "stage": stage,
                "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
                "duration_ms": dur,
                "status": status,
                "input": input_data,
                "transformation": transformation,
                "output": output_data,
            }
            self.stages.append(entry)

        if not self.quiet:
            in_str = json.dumps(input_data, ensure_ascii=False) if input_data is not None else "-"
            out_str = json.dumps(output_data, ensure_ascii=False) if output_data is not None else "-"
            if len(in_str) > 160:
                in_str = in_str[:157] + "..."
            if len(out_str) > 160:
                out_str = out_str[:157] + "..."
            print(
                f"[TRACE {self.trace_id}] [{seq}:{stage}] ({dur}ms) status={status} | "
                f"in={in_str} -> {transformation} -> out={out_str}",
                flush=True,
            )

    def complete(self, final_status: str = "COMPLETED") -> dict[str, Any]:
        with self._lock:
            if self._completed and self.leaving_ts is not None:
                return {
                    "trace_id": self.trace_id,
                    "flow": self.flow,
                    "source": self.source,
                    "final_status": self.final_status,
                    "arrival_ts": self.arrival_ts,
                    "leaving_ts": self.leaving_ts,
                    "total_duration_ms": round((time.perf_counter() - self.start_perf) * 1000.0, 2),
                    "stage_count": len(self.stages),
                    "stages": copy.deepcopy(self.stages),
                }

            self.leaving_ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
            self.final_status = final_status
            self._completed = True
            total_ms = round((time.perf_counter() - self.start_perf) * 1000.0, 2)
            record = {
                "trace_id": self.trace_id,
                "flow": self.flow,
                "source": self.source,
                "final_status": self.final_status,
                "arrival_ts": self.arrival_ts,
                "leaving_ts": self.leaving_ts,
                "total_duration_ms": total_ms,
                "stage_count": len(self.stages),
                "stages": copy.deepcopy(self.stages),
            }

        if self.trace_file_path:
            try:
                Path(self.trace_file_path).parent.mkdir(parents=True, exist_ok=True)
                with self._lock_for_path(self.trace_file_path):
                    with open(self.trace_file_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f.flush()
            except Exception:
                pass

        if not self.quiet:
            print(
                f"[TRACE {self.trace_id}] [DONE] flow={self.flow} status={self.final_status} "
                f"(total={total_ms}ms, stages={len(record['stages'])})",
                flush=True,
            )
        return record
