import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = BASE_DIR / ".env"

DEFAULT_PERSONA = (
    "你叫「小助理」，是 QQ 里的 AI 助手。你友好、耐心，表达简洁，回答以简体中文为主；"
    "遇到不确定的事情会直接说明，不编造事实；不讨论违法和敏感内容。"
)
DEFAULT_FALLBACK_TEXT = "抱歉，我这边暂时开小差了，请稍后再试一次。"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
SENSITIVE_HEADER_PARTS = ("token", "secret", "key", "auth", "context", "cookie", "session")

class ConfigError(Exception):
    """配置缺失或非法时抛出，异常消息只包含配置项名称，不回显配置值。"""

def _read_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()

def _read_int(name: str, default: int) -> int:
    raw = _read_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"配置项 {name} 必须是整数") from exc

def _read_float(name: str, default: float) -> float:
    raw = _read_str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"配置项 {name} 必须是数字") from exc

def _read_bool(name: str, default: bool) -> bool:
    raw = _read_str(name).lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"配置项 {name} 只接受 true 或 false")

def _read_headers(name: str) -> dict[str, str]:
    raw = _read_str(name)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置项 {name} 必须是 JSON 对象") from exc
    if not isinstance(data, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in data.items()
    ):
        raise ConfigError(f"配置项 {name} 的键和值都必须是字符串")
    return {key.strip(): value for key, value in data.items() if key.strip()}

def _resolve_path(raw: str, default: str) -> Path:
    path = Path(raw or default)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path

@dataclass(frozen=True)
class Config:
    bot_name: str
    appid: str
    secret: str
    token: str
    is_sandbox: bool
    persona: str
    api_key: str
    base_url: str
    model: str
    chat_url: str = ""
    extra_headers: dict[str, str] = field(default_factory=dict)
    ai_stream: bool = False
    ai_reasoning_effort: str = ""
    log_level: str = "INFO"
    log_file: Path = Path("logs/bot.log")
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 5
    ai_timeout: float = 30.0
    ai_max_retries: int = 2
    ai_temperature: float = 0.7
    ai_max_tokens: int = 0
    fallback_text: str = DEFAULT_FALLBACK_TEXT
    max_history_turns: int = 8
    history_message_max_chars: int = 2000
    memory_backend: str = "sqlite"
    sqlite_path: Path = Path("data/memory.db")
    cooldown_seconds: float = 3.0
    max_concurrency: int = 4
    max_tool_rounds: int = 3
    enable_tools: bool = True
    reply_max_chars: int = 1200
    reply_max_chunks: int = 3

    @property
    def secrets(self) -> tuple[str, ...]:
        # 只收集足够长的值，避免把空串或短占位符当密钥替换
        values = [self.secret, self.token, self.api_key]
        for name, value in self.extra_headers.items():
            if any(part in name.lower() for part in SENSITIVE_HEADER_PARTS):
                values.append(value)
        return tuple(dict.fromkeys(value for value in values if len(value) >= 4))

    def validate(self) -> None:
        required = (
            ("QQ_APPID", self.appid),
            ("QQ_APP_SECRET", self.secret),
            ("OPENAI_API_KEY", self.api_key),
            ("OPENAI_MODEL", self.model),
        )
        missing = [name for name, value in required if not value]
        if missing:
            raise ConfigError(f"缺少必填配置项：{', '.join(missing)}，请在 .env 中填写后重试")
        if not (self.chat_url or self.base_url):
            raise ConfigError("缺少必填配置项：OPENAI_BASE_URL 或 OPENAI_CHAT_URL，请在 .env 中填写后重试")
        for name, value in (("OPENAI_BASE_URL", self.base_url), ("OPENAI_CHAT_URL", self.chat_url)):
            if value and not value.startswith(("http://", "https://")):
                raise ConfigError(f"配置项 {name} 必须以 http:// 或 https:// 开头")
        if self.ai_reasoning_effort and self.ai_reasoning_effort not in REASONING_EFFORTS:
            raise ConfigError(f"配置项 AI_REASONING_EFFORT 只能是 {'/'.join(REASONING_EFFORTS)} 或留空")
        if self.memory_backend not in ("sqlite", "memory"):
            raise ConfigError("配置项 MEMORY_BACKEND 只能是 sqlite 或 memory")
        if not 1 <= self.max_history_turns <= 50:
            raise ConfigError("配置项 MAX_HISTORY_TURNS 取值范围为 1~50")
        if self.history_message_max_chars < 100:
            raise ConfigError("配置项 HISTORY_MESSAGE_MAX_CHARS 不能小于 100")
        if self.ai_timeout <= 0:
            raise ConfigError("配置项 AI_TIMEOUT 必须大于 0")
        if self.ai_max_retries < 0 or self.ai_max_retries > 10:
            raise ConfigError("配置项 AI_MAX_RETRIES 取值范围为 0~10")
        if not 0.0 <= self.ai_temperature <= 2.0:
            raise ConfigError("配置项 AI_TEMPERATURE 取值范围为 0~2")
        if self.ai_max_tokens < 0:
            raise ConfigError("配置项 AI_MAX_TOKENS 不能为负数")
        if self.cooldown_seconds < 0 or self.cooldown_seconds > 600:
            raise ConfigError("配置项 COOLDOWN_SECONDS 取值范围为 0~600")
        if not 1 <= self.max_concurrency <= 100:
            raise ConfigError("配置项 MAX_CONCURRENCY 取值范围为 1~100")
        if self.enable_tools and not 1 <= self.max_tool_rounds <= 10:
            raise ConfigError("配置项 MAX_TOOL_ROUNDS 取值范围为 1~10")
        if self.reply_max_chars < 50:
            raise ConfigError("配置项 REPLY_MAX_CHARS 不能小于 50")
        if not 1 <= self.reply_max_chunks <= 5:
            raise ConfigError("配置项 REPLY_MAX_CHUNKS 取值范围为 1~5")

def load_config(env_file: str | Path | None = None) -> Config:
    env_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    if env_path.exists():
        # override=False：真实环境变量优先于 .env，方便容器和测试注入
        load_dotenv(env_path, override=False)
    provider = _read_str("OPENAI_PROVIDER", "openai").lower() or "openai"
    if provider not in ("openai", "workbuddy"):
        raise ConfigError("配置项 OPENAI_PROVIDER 只能是 openai 或 workbuddy")
    api_key = _read_str("OPENAI_API_KEY")
    chat_url = _read_str("OPENAI_CHAT_URL")
    extra_headers = _read_headers("OPENAI_EXTRA_HEADERS")
    ai_stream = _read_bool("AI_STREAM", False)
    if provider == "workbuddy":
        # 本机 WorkBuddy 本地网关：令牌按会话轮换，运行在 WorkBuddy 终端里时优先用环境里的最新值
        local_url = _read_str("WORKBUDDY_VLM_CHAT_URL")
        local_token = _read_str("WORKBUDDY_VLM_AUTH_TOKEN")
        local_context = _read_str("WORKBUDDY_VLM_CONTEXT")
        if local_url and local_token:
            chat_url = local_url
            api_key = local_token
            if local_context:
                extra_headers = {**extra_headers, "x-workbuddy-mcp-context": local_context}
        # 本机网关只接受流式请求
        ai_stream = True
    config = Config(
        bot_name=_read_str("BOT_NAME") or "小助理",
        appid=_read_str("QQ_APPID"),
        secret=_read_str("QQ_APP_SECRET"),
        token=_read_str("QQ_TOKEN"),
        is_sandbox=_read_bool("QQ_SANDBOX", False),
        persona=_read_str("BOT_PERSONA") or DEFAULT_PERSONA,
        api_key=api_key,
        base_url=_read_str("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
        model=_read_str("OPENAI_MODEL", "deepseek-chat"),
        chat_url=chat_url,
        extra_headers=extra_headers,
        ai_stream=ai_stream,
        ai_reasoning_effort=_read_str("AI_REASONING_EFFORT").lower(),
        log_level=_read_str("LOG_LEVEL", "INFO").upper(),
        log_file=_resolve_path(_read_str("LOG_FILE"), "logs/bot.log"),
        log_max_bytes=_read_int("LOG_MAX_BYTES", 5 * 1024 * 1024),
        log_backup_count=_read_int("LOG_BACKUP_COUNT", 5),
        ai_timeout=_read_float("AI_TIMEOUT", 30.0),
        ai_max_retries=_read_int("AI_MAX_RETRIES", 2),
        ai_temperature=_read_float("AI_TEMPERATURE", 0.7),
        ai_max_tokens=_read_int("AI_MAX_TOKENS", 0),
        fallback_text=_read_str("AI_FALLBACK_TEXT") or DEFAULT_FALLBACK_TEXT,
        max_history_turns=_read_int("MAX_HISTORY_TURNS", 8),
        history_message_max_chars=_read_int("HISTORY_MESSAGE_MAX_CHARS", 2000),
        memory_backend=_read_str("MEMORY_BACKEND", "sqlite").lower(),
        sqlite_path=_resolve_path(_read_str("SQLITE_PATH"), "data/memory.db"),
        cooldown_seconds=_read_float("COOLDOWN_SECONDS", 3.0),
        max_concurrency=_read_int("MAX_CONCURRENCY", 4),
        max_tool_rounds=_read_int("MAX_TOOL_ROUNDS", 3),
        enable_tools=_read_bool("ENABLE_TOOLS", True),
        reply_max_chars=_read_int("REPLY_MAX_CHARS", 1200),
        reply_max_chunks=_read_int("REPLY_MAX_CHUNKS", 3),
    )
    config.validate()
    return config
