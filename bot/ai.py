import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Config
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

class AIError(Exception):
    """AI 接口调用失败（已重试或不可重试）。"""

class _AIHttpError(AIError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"AI 接口返回 HTTP {status}")
        self.status = status
        self.body = body

@dataclass
class AIResult:
    text: str
    used_tools: list[str] = field(default_factory=list)
    degraded: bool = False

def _build_chat_url(base_url: str, chat_url: str = "") -> str:
    explicit = chat_url.strip()
    if explicit:
        if not explicit.startswith(("http://", "https://")):
            raise AIError("OPENAI_CHAT_URL 必须以 http:// 或 https:// 开头")
        return explicit
    base = base_url.strip().rstrip("/")
    if not base:
        raise AIError("OPENAI_BASE_URL 为空")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"

def _clip(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "…"

def _looks_like_unsupported_tools(body: str) -> bool:
    lower = body.lower()
    return "tool" in lower or "function" in lower

def _extract_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    # 兼容部分服务把 content 返回为分段列表的情况
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    return ""

def _build_assistant_tool_message(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
    }

def _parse_tool_call(call: dict[str, Any]) -> tuple[str, str]:
    function = call.get("function") or {}
    name = str(function.get("name") or "")
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {}, ensure_ascii=False)
    return name, arguments

class AIChatClient:
    """OpenAI 兼容 /chat/completions 客户端：超时、重试、流式、工具调用与降级。"""

    def __init__(self, config: Config, tools: ToolRegistry) -> None:
        self._config = config
        self._tools = tools
        self._url = _build_chat_url(config.base_url, config.chat_url)
        self._timeout = httpx.Timeout(config.ai_timeout, connect=min(10.0, config.ai_timeout))
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(self, messages: list[dict[str, Any]], tools_enabled: bool = True) -> AIResult:
        conversation = [dict(item) for item in messages]
        used_tools: list[str] = []
        degraded = not tools_enabled or not self._tools.names()
        max_rounds = self._config.max_tool_rounds
        round_index = 0
        while round_index <= max_rounds:
            offer_tools = not degraded and round_index < max_rounds
            payload: dict[str, Any] = {
                "model": self._config.model,
                "messages": conversation,
                "stream": self._config.ai_stream,
                "temperature": self._config.ai_temperature,
            }
            if self._config.ai_max_tokens > 0:
                payload["max_tokens"] = self._config.ai_max_tokens
            if self._config.ai_reasoning_effort:
                payload["reasoning_effort"] = self._config.ai_reasoning_effort
            if offer_tools:
                payload["tools"] = self._tools.specs()
                payload["tool_choice"] = "auto"
            try:
                message = await self._request_with_retry(payload)
            except _AIHttpError as exc:
                if offer_tools and exc.status == 400 and _looks_like_unsupported_tools(exc.body):
                    # 部分兼容接口不支持 function calling，降级为纯文本对话而不是直接失败
                    logger.warning("AI 接口不支持工具调用，已降级为纯文本对话：%s", _clip(exc.body, 200))
                    degraded = True
                    continue
                raise
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                text = _extract_content(message)
                if not text:
                    raise AIError("AI 返回了空内容")
                return AIResult(text=text, used_tools=used_tools, degraded=degraded)
            if not offer_tools:
                text = _extract_content(message)
                if text:
                    return AIResult(text=text, used_tools=used_tools, degraded=degraded)
                raise AIError("AI 在工具调用轮次用尽后仍未给出回答")
            conversation.append(_build_assistant_tool_message(message))
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                name, arguments = _parse_tool_call(call)
                logger.info("调用工具 name=%s arguments=%s", name or "?", _clip(arguments, 200))
                output = await self._tools.execute(name, arguments)
                used_tools.append(name)
                logger.info("工具返回 name=%s output=%s", name or "?", _clip(output, 200))
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call.get("id", "")),
                        "content": output,
                    }
                )
            round_index += 1
        raise AIError("AI 工具调用轮次超限")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self._config.extra_headers)
        return headers

    async def _request_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempts = max(0, self._config.ai_max_retries) + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self._request_once(payload)
            except _AIHttpError as exc:
                last_error = exc
                if exc.status not in _RETRYABLE_STATUS:
                    raise
                logger.warning(
                    "AI 接口返回 HTTP %s（第 %d/%d 次），响应片段：%s",
                    exc.status,
                    attempt + 1,
                    attempts,
                    _clip(exc.body, 200),
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                logger.warning("AI 接口网络异常（第 %d/%d 次）：%s", attempt + 1, attempts, type(exc).__name__)
            if attempt + 1 < attempts:
                await asyncio.sleep(min(8.0, 2.0 ** attempt))
        raise AIError(f"AI 接口重试 {attempts} 次后仍失败") from last_error

    async def _request_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._config.ai_stream:
            return await self._stream_once(payload)
        data = await self._post_once(payload)
        return self._first_message(data)

    async def _post_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._client.post(self._url, json=payload, headers=self._headers())
        if response.status_code >= 400:
            raise _AIHttpError(response.status_code, response.text[:500])
        try:
            data = response.json()
        except ValueError as exc:
            raise AIError("AI 接口返回的不是合法 JSON") from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise AIError("AI 接口响应缺少 choices 字段")
        return data

    async def _stream_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        content_parts: list[str] = []
        tool_calls: dict[int, dict[str, Any]] = {}
        async with self._client.stream("POST", self._url, json=payload, headers=self._headers()) as response:
            if response.status_code >= 400:
                raw = await response.aread()
                raise _AIHttpError(response.status_code, raw.decode("utf-8", "replace")[:500])
            content_type = response.headers.get("content-type", "").lower()
            if "text/event-stream" not in content_type:
                # 少数网关在 stream=true 时仍返回整段 JSON，按非流式兼容
                raw = await response.aread()
                try:
                    data = json.loads(raw.decode("utf-8", "replace"))
                except ValueError as exc:
                    raise AIError("AI 接口返回的不是合法 JSON") from exc
                return self._first_message(data)
            async for line in response.aiter_lines():
                text = line.strip()
                if not text or text.startswith(":") or not text.startswith("data:"):
                    continue
                chunk = text[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except ValueError:
                    continue
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    continue
                delta = choices[0].get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if isinstance(delta.get("content"), str):
                    content_parts.append(delta["content"])
                for call in delta.get("tool_calls") or []:
                    self._merge_tool_call(tool_calls, call)
        return {
            "role": "assistant",
            "content": "".join(content_parts),
            "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
        }

    @staticmethod
    def _merge_tool_call(store: dict[int, dict[str, Any]], call: Any) -> None:
        if not isinstance(call, dict):
            return
        index = call.get("index")
        if not isinstance(index, int):
            index = len(store)
        item = store.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if call.get("id"):
            item["id"] = str(call["id"])
        if call.get("type"):
            item["type"] = str(call["type"])
        function = call.get("function")
        if not isinstance(function, dict):
            return
        name = str(function.get("name") or "")
        if name and name != item["function"]["name"]:
            item["function"]["name"] += name
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            item["function"]["arguments"] += arguments

    @staticmethod
    def _first_message(data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict) or not data.get("choices"):
            raise AIError("AI 接口响应缺少 choices 字段")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIError("AI 接口响应 choices 为空")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise AIError("AI 接口响应缺少 message 字段")
        return message
