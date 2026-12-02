"""Run bare `async def test_*` coroutines without pytest-asyncio.

The suite is deliberately dependency-free (stdlib unittest plus a handful of
pytest-style coroutine tests in tests/test_priority.py). Plain pytest refuses
coroutine test functions unless a plugin claims them, so this shim runs them on
a fresh event loop and steps aside as soon as pytest-asyncio or an explicit
anyio marker is in play.
"""
from __future__ import annotations

import asyncio
import inspect


def pytest_pyfunc_call(pyfuncitem):
    pluginmanager = pyfuncitem.config.pluginmanager
    if pluginmanager.hasplugin("asyncio"):
        return None
    if pyfuncitem.get_closest_marker("anyio") is not None:
        return None
    func = pyfuncitem.obj
    if not inspect.iscoroutinefunction(func):
        return None
    argnames = pyfuncitem._fixtureinfo.argnames
    kwargs = {name: pyfuncitem.funcargs[name] for name in argnames}
    asyncio.run(func(**kwargs))
    return True
