import asyncio
from typing import AsyncGenerator, Callable, Any

class FIFOQueue:
    def __init__(self):
        self.lock = asyncio.Lock()

    async def execute_stream(self, generator_func: Callable[..., AsyncGenerator[Any, None]], *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        """
        Acquires the serialization lock, yields from the stream generator,
        and releases the lock only when the stream is fully consumed.
        """
        async with self.lock:
            async for chunk in generator_func(*args, **kwargs):
                yield chunk

    async def execute(self, coro_func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Acquires the serialization lock, runs the coroutine, and releases the lock.
        """
        async with self.lock:
            return await coro_func(*args, **kwargs)
