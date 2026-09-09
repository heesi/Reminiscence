"""结构化日志工具。"""

from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    """进程启动时配置根 logger（仅执行一次）。"""
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_stage_event(
    logger: logging.Logger,
    event: str,
    *,
    job_id: str | None = None,
    stage: str | None = None,
    elapsed_ms: float | None = None,
    **extra: Any,
) -> None:
    """输出带 job_id / stage 等字段的结构化 stage 日志。"""
    parts: list[str] = [event]
    if job_id:
        parts.append(f"job_id={job_id}")
    if stage:
        parts.append(f"stage={stage}")
    if elapsed_ms is not None:
        parts.append(f"elapsed_ms={elapsed_ms:.1f}")
    for key, value in extra.items():
        parts.append(f"{key}={value}")
    logger.info(" ".join(parts))
