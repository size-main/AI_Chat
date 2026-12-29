import asyncio
import logging
import signal
import sys
import time

from bot.ai import AIChatClient
from bot.client import QQBotClient
from bot.commands import CommandRouter
from bot.config import Config, ConfigError, load_config
from bot.handler import MessageHandler
from bot.logger import setup_logging
from bot.memory import SessionMemory
from bot.ratelimit import SessionThrottle
from bot.tools import build_default_registry

logger = logging.getLogger("qqbot.main")

def build_memory(config: Config) -> SessionMemory:
    db_path = config.sqlite_path if config.memory_backend == "sqlite" else None
    return SessionMemory(
        max_turns=config.max_history_turns,
        max_message_chars=config.history_message_max_chars,
        db_path=db_path,
    )

async def run_bot() -> None:
    config = load_config()
    setup_logging(
        config.log_level,
        config.log_file,
        config.secrets,
        max_bytes=config.log_max_bytes,
        backup_count=config.log_backup_count,
    )
    logger.info(
        "配置加载完成 bot=%s sandbox=%s model=%s tools=%s memory=%s",
        config.bot_name,
        config.is_sandbox,
        config.model,
        config.enable_tools,
        config.memory_backend,
    )
    await supervise(config)

async def supervise(config: Config) -> None:
    """进程级守护：botpy 自身会做会话重连，这里兜底登录失败、连接整体退出等情况。"""
    stop = asyncio.Event()
    install_stop_handlers(stop)
    backoff = 1.0
    while not stop.is_set():
        started_at = time.monotonic()
        try:
            await run_session(config, stop)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("机器人会话异常退出，准备自动重连")
        if stop.is_set():
            break
        if time.monotonic() - started_at > 60.0:
            backoff = 1.0
        logger.warning("机器人连接已结束，%.1f 秒后自动重连", backoff)
        try:
            await asyncio.wait_for(stop.wait(), timeout=backoff)
        except asyncio.TimeoutError:
            pass
        backoff = min(backoff * 2.0, 60.0)
    logger.info("机器人已停止")

async def run_session(config: Config, stop: asyncio.Event) -> None:
    memory = build_memory(config)
    await memory.open()
    tools = build_default_registry()
    ai = AIChatClient(config, tools)
    throttle = SessionThrottle(config.cooldown_seconds, config.max_concurrency)
    commands = CommandRouter(config, memory, tools)
    handler = MessageHandler(config, ai, memory, throttle, commands, tools)
    client = QQBotClient(config, handler)
    stop_task = asyncio.create_task(stop.wait())
    start_task = asyncio.create_task(client.start(appid=config.appid, secret=config.secret))
    try:
        done, _ = await asyncio.wait({start_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        if start_task in done:
            exc = start_task.exception()
            if exc is not None:
                raise exc
        else:
            logger.info("收到退出信号，正在关闭机器人")
    finally:
        stop_task.cancel()
        if not start_task.done():
            start_task.cancel()
            try:
                await start_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("关闭机器人会话时出错")
        try:
            await client.close()
        except Exception:
            logger.exception("关闭客户端连接出错")
        await ai.close()
        await memory.close()

def install_stop_handlers(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            # Windows 不支持 add_signal_handler，Ctrl+C 会由 asyncio.run 转成 KeyboardInterrupt 取消主任务
            continue

def main() -> int:
    try:
        asyncio.run(run_bot())
    except ConfigError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已手动停止。")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
