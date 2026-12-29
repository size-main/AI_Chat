import asyncio
import time
import weakref
from contextlib import asynccontextmanager
from typing import AsyncIterator

class SessionThrottle:
    """同一会话串行处理并做冷却限流，全局用信号量限制 AI 并发数。"""

    def __init__(self, cooldown_seconds: float, max_concurrency: int, max_sessions: int = 2000) -> None:
        self._cooldown = max(0.0, cooldown_seconds)
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._last_active: dict[str, float] = {}
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._max_sessions = max(16, max_sessions)

    def session_lock(self, session_id: str) -> asyncio.Lock:
        # 弱引用保证没人持有或等待的锁会被自动回收，字典不会随会话数无限变大
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    def cooldown_remaining(self, session_id: str) -> float:
        if self._cooldown <= 0:
            return 0.0
        last = self._last_active.get(session_id)
        if last is None:
            return 0.0
        return max(0.0, self._cooldown - (time.monotonic() - last))

    def mark_active(self, session_id: str) -> None:
        self._last_active[session_id] = time.monotonic()
        if len(self._last_active) > self._max_sessions:
            self._prune_activity()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self._semaphore.acquire()
        try:
            yield
        finally:
            self._semaphore.release()

    def _prune_activity(self) -> None:
        cutoff = time.monotonic() - 3600.0
        expired = [key for key, value in self._last_active.items() if value < cutoff]
        for key in expired:
            self._last_active.pop(key, None)
        if len(self._last_active) <= self._max_sessions:
            return
        oldest = sorted(self._last_active.items(), key=lambda item: item[1])
        for key, _ in oldest[: len(oldest) // 2]:
            self._last_active.pop(key, None)
