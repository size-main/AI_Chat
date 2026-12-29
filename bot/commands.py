import logging
import re
from dataclasses import dataclass
from typing import Awaitable, Callable

from .config import Config
from .memory import SessionMemory
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

PERSONA_MAX_CHARS = 500
_PERSONA_RESET_WORDS = {"默认", "重置", "恢复默认", "清除", "default", "reset"}
_COMMAND_LIKE = re.compile(r"^/([A-Za-z\u4e00-\u9fff_?]{1,16})(?:\s+|$)")

@dataclass(frozen=True)
class CommandMatch:
    name: str
    args: str

def looks_like_command(text: str) -> bool:
    return _COMMAND_LIKE.match(text.strip()) is not None

class CommandRouter:
    """斜杠命令路由：命令只读写本地状态，不消耗 AI 配额也不触发限流。"""

    def __init__(self, config: Config, memory: SessionMemory, tools: ToolRegistry) -> None:
        self._config = config
        self._memory = memory
        self._tools = tools
        self._handlers: dict[str, Callable[[str, str], Awaitable[str]]] = {
            "help": self._cmd_help,
            "帮助": self._cmd_help,
            "h": self._cmd_help,
            "?": self._cmd_help,
            "reset": self._cmd_reset,
            "重置": self._cmd_reset,
            "clear": self._cmd_reset,
            "persona": self._cmd_persona,
            "人格": self._cmd_persona,
            "tools": self._cmd_tools,
            "工具": self._cmd_tools,
        }

    def parse(self, text: str) -> CommandMatch | None:
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped[1:].split(None, 1)
        if not parts:
            return None
        name = parts[0].lower()
        if name not in self._handlers:
            return None
        args = parts[1].strip() if len(parts) > 1 else ""
        return CommandMatch(name=name, args=args)

    async def execute(self, match: CommandMatch, session_id: str) -> str:
        handler = self._handlers.get(match.name)
        if handler is None:
            return "未知命令，发送 /help 查看可用命令。"
        try:
            return await handler(match.args, session_id)
        except Exception:
            logger.exception("命令执行异常 name=%s session=%s", match.name, session_id)
            return "命令执行出错了，请稍后再试。"

    async def _cmd_help(self, args: str, session_id: str) -> str:
        config = self._config
        return (
            f"「{config.bot_name}」使用帮助\n"
            "直接发消息即可对话（群聊里需要 @我）。\n"
            "可用命令：\n"
            "/help 或 /帮助 — 查看本帮助\n"
            "/reset 或 /重置 — 清空当前会话的上下文记忆\n"
            "/人格 — 查看当前人格设定\n"
            "/人格 <内容> — 设置当前会话的专属人格（只对本会话生效）\n"
            "/人格 默认 — 恢复默认人格\n"
            "/tools 或 /工具 — 查看可用工具\n"
            f"提示：同一会话 {config.cooldown_seconds:g} 秒内只能触发一次 AI 回复；"
            f"记忆保留最近 {config.max_history_turns} 轮对话。"
        )

    async def _cmd_reset(self, args: str, session_id: str) -> str:
        await self._memory.clear(session_id)
        return "已清空当前会话的上下文记忆，人格设置保留。"

    async def _cmd_persona(self, args: str, session_id: str) -> str:
        if not args:
            custom = await self._memory.get_persona(session_id)
            if custom:
                return f"当前会话使用自定义人格：\n{custom}\n\n发送「/人格 默认」可恢复默认人格。"
            return f"当前会话使用默认人格：\n{self._config.persona}\n\n发送「/人格 <内容>」可设置本会话专属人格。"
        if args.lower() in _PERSONA_RESET_WORDS:
            await self._memory.set_persona(session_id, None)
            return "已恢复默认人格。"
        if len(args) > PERSONA_MAX_CHARS:
            return f"人格内容太长了（{len(args)} 字），请控制在 {PERSONA_MAX_CHARS} 字以内。"
        await self._memory.set_persona(session_id, args)
        return f"已设置本会话专属人格：\n{args}"

    async def _cmd_tools(self, args: str, session_id: str) -> str:
        items = self._tools.describe()
        if not items:
            return "当前没有注册任何工具。"
        state = "已启用" if self._config.enable_tools else "已在配置中关闭（ENABLE_TOOLS=false）"
        lines = [f"工具调用{state}，已注册 {len(items)} 个工具："]
        lines.extend(f"- {name}：{description}" for name, description in items)
        return "\n".join(lines)
