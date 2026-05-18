"""Minimal Windows-friendly shim for packages that unconditionally import uvloop.

Orbax only needs `new_event_loop()`, so this shim delegates to asyncio.
"""

from __future__ import annotations

import asyncio


def new_event_loop() -> asyncio.AbstractEventLoop:
    return asyncio.new_event_loop()


def install() -> None:
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

