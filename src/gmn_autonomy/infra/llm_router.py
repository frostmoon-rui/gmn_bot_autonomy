import asyncio
from collections.abc import Awaitable, Callable
import time

ModelCaller = Callable[[str, str], Awaitable[str | None]]


class LLMRouter:
    """Use an injected provider with a deadline, fixed concurrency and bounded recovery."""

    def __init__(self, caller: ModelCaller, *, timeout=8, clock=time.monotonic):
        self.caller, self.timeout, self.clock = caller, timeout, clock
        self.capacity = asyncio.Semaphore(2)
        self.failures = 0
        self.blocked_until = 0.0

    async def complete(self, instruction, payload):
        if self.clock() < self.blocked_until:
            return None
        try:
            async with asyncio.timeout(self.timeout):
                async with self.capacity:
                    if self.clock() < self.blocked_until:
                        return None
                    answer = await self.caller(instruction, payload)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("No model reply")
        except Exception:
            self.failures += 1
            if self.failures >= 2:
                self.blocked_until = self.clock() + 60
            return None
        self.failures = 0
        self.blocked_until = 0.0
        return answer.strip()[:1600]
