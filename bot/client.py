import logging
from typing import Awaitable, Callable

import botpy
from botpy.manage import GroupManageEvent
from botpy.message import C2CMessage, GroupMessage, Message as GuildMessage

from .config import Config
from .handler import MessageHandler, clean_content

logger = logging.getLogger(__name__)

SendFunc = Callable[[str], Awaitable[None]]

class ReplySequence:
    """同一条被动回复的多次发送共用 msg_id，msg_seq 必须递增，否则相同序号会被平台拒绝。"""

    def __init__(self) -> None:
        self._value = 0

    def next(self) -> int:
        self._value += 1
        return self._value

class QQBotClient(botpy.Client):
    def __init__(self, config: Config, handler: MessageHandler) -> None:
        # public_messages 订阅单聊 C2C 与 QQ 群 @ 消息，public_guild_messages 订阅频道 @ 消息
        intents = botpy.Intents(public_messages=True, public_guild_messages=True)
        super().__init__(
            intents=intents,
            timeout=10,
            is_sandbox=config.is_sandbox,
            bot_log=True,
            ext_handlers=False,
        )
        self._config = config
        self._handler = handler

    async def on_ready(self) -> None:
        robot = getattr(self, "robot", None)
        logger.info(
            "机器人已就绪 name=%s id=%s sandbox=%s",
            getattr(robot, "name", "未知"),
            getattr(robot, "id", "未知"),
            self._config.is_sandbox,
        )

    async def on_error(self, event_method: str, *args, **kwargs) -> None:
        # botpy 在事件协程抛异常时会调用这里，记录完整堆栈但不会中断其他事件
        logger.exception("事件处理出现未捕获异常：%s", event_method)

    def ws_dispatch(self, event: str, *args, **kwargs) -> None:
        # 只把群相关事件打到 INFO，用来区分“平台没下发”和“下发了但业务没处理”
        if event.startswith("group"):
            logger.info("网关事件：%s", event)
        super().ws_dispatch(event, *args, **kwargs)

    async def on_group_add_robot(self, event: GroupManageEvent) -> None:
        logger.info("机器人被拉入群聊 group_openid=%s", event.group_openid)

    async def on_group_del_robot(self, event: GroupManageEvent) -> None:
        logger.info("机器人被移出群聊 group_openid=%s", event.group_openid)

    async def on_c2c_message_create(self, message: C2CMessage) -> None:
        openid = getattr(message.author, "user_openid", None)
        if not openid or not message.id:
            return
        sequence = ReplySequence()

        async def send(text: str) -> None:
            # 被动回复必须带上原消息 msg_id，平台限制 5 分钟内且最多回复 5 次
            await self.api.post_c2c_message(
                openid=openid,
                msg_type=0,
                msg_id=message.id,
                msg_seq=sequence.next(),
                content=text,
            )

        await self._handler.handle(
            session_id=f"c2c:{openid}",
            user_id=openid,
            raw_content=message.content or "",
            send=send,
        )

    async def on_group_at_message_create(self, message: GroupMessage) -> None:
        group_openid = message.group_openid
        if not group_openid or not message.id:
            return
        member_openid = getattr(message.author, "member_openid", None) or "unknown"
        sequence = ReplySequence()

        async def send(text: str) -> None:
            await self.api.post_group_message(
                group_openid=group_openid,
                msg_type=0,
                msg_id=message.id,
                msg_seq=sequence.next(),
                content=text,
            )

        await self._handler.handle(
            session_id=f"group:{group_openid}",
            user_id=member_openid,
            raw_content=message.content or "",
            send=send,
        )

    async def on_at_message_create(self, message: GuildMessage) -> None:
        # 频道场景下机器人自己发的消息也会下发事件，必须先过滤掉
        if getattr(message.author, "bot", False):
            return
        robot = getattr(self, "robot", None)
        robot_id = getattr(robot, "id", None)
        if robot_id is not None and str(getattr(message.author, "id", "")) == str(robot_id):
            return
        channel_id = message.channel_id
        if not channel_id or not message.id:
            return

        async def send(text: str) -> None:
            await self.api.post_message(channel_id=channel_id, msg_id=message.id, content=text)

        await self._handler.handle(
            session_id=f"guild:{channel_id}",
            user_id=str(getattr(message.author, "id", "unknown")),
            raw_content=clean_content(message.content or ""),
            send=send,
        )
