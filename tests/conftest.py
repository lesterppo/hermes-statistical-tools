"""Standalone test bootstrap.

Inside Hermes, ``tools.registry`` is the real registry and is used as-is.
On a fresh clone of this repo there is no ``tools/registry.py`` (shipping one
would risk overwriting Hermes' own registry on a legacy ``cp tools/*.py``
install), so inject a minimal stub with the same register/get_entry contract.
Tool modules also carry their own fallback registry for standalone import;
this stub exists so ``test_registry_registration`` can assert against it.
"""
import sys
import types

try:
    import tools.registry  # noqa: F401  (real Hermes registry)
except ImportError:
    _tools = types.ModuleType("tools")
    _tools.__path__ = []
    _reg_mod = types.ModuleType("tools.registry")

    class _StubRegistry:
        def __init__(self):
            self._entries = {}

        def register(self, name=None, toolset=None, schema=None, handler=None,
                     check_fn=None, emoji=None, **kw):
            self._entries[name] = types.SimpleNamespace(
                name=name, toolset=toolset, schema=schema, handler=handler,
                check_fn=check_fn, emoji=emoji, is_async=False)

        def get_entry(self, name):
            return self._entries.get(name)

    _reg_mod.registry = _StubRegistry()
    sys.modules.setdefault("tools", _tools)
    sys.modules["tools.registry"] = _reg_mod
