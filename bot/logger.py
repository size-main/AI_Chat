import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

def redact_text(text: str, secrets: Iterable[str]) -> str:
    if not text:
        return text
    result = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, "***")
    return result

class RedactingFormatter(logging.Formatter):
    """在Formatter出口统一脱敏，覆盖消息、异常栈等所有最终输出。"""

    def __init__(self, fmt: str, datefmt: str, secrets: Iterable[str]) -> None:
        super().__init__(fmt, datefmt)
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s and len(s) >= 4)

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record), self._secrets)

def setup_logging(
    level: str,
    log_file: Path,
    secrets: Iterable[str],
    *,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> None:
    level_value = getattr(logging, level.upper(), logging.INFO)
    secret_values = tuple(secrets)
    formatter = RedactingFormatter(LOG_FORMAT, DATE_FORMAT, secret_values)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    # 清掉第三方库在导入阶段挂上的默认Handler，避免重复输出和绕过脱敏
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(level_value)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level_value)
    console_handler.setFormatter(formatter)
    file_handler = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    file_handler.setLevel(level_value)
    file_handler.setFormatter(formatter)
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # botpy 在 DEBUG 级别会打印请求头（含 access_token），这里强制不低于 INFO
    logging.getLogger("botpy").setLevel(max(level_value, logging.INFO))
    for noisy in ("httpx", "httpcore", "aiohttp", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
