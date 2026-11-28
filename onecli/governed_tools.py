"""Finite host-granted effects for an isolated, request-budgeted agent.

Only a trusted embedding host constructs these grants. Schemas describe calls;
the host authorizer decides authority. Handlers must enforce their own durable
idempotency, cancellation, child-budget inheritance and deadlines. This adapter
never imports a handler, runs a command or accepts grants from model text.
"""
import copy
import json
import re
import threading
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ToolGrant:
    name: str
    description: str
    parameters: dict
    authorize: Callable[[dict], bool]
    handler: Callable[[dict], str]


def _arguments(arguments, max_bytes):
    if type(arguments) is not dict:
        raise ValueError('tool arguments must be an object')
    encoded = json.dumps(arguments, allow_nan=False, ensure_ascii=True)
    if len(encoded.encode('utf-8')) > max_bytes:
        raise ValueError('tool arguments exceed host limit')
    return json.loads(encoded)


def _permits(grant, arguments):
    # Resolve decision behavior through this module at every call, so existing
    # adapters observe a behavior reload without replenishing their state.
    return grant.authorize(copy.deepcopy(arguments)) is True


class GovernedTools:
    """No builtin tools, native children, hooks, MCP or code-mode escape.

    Effects run serially; every admitted attempt consumes a call, even on error.
    An ambiguous handler failure permanently closes this instance. Reconstructing
    it is a new host grant, never recovery authorization. Host callbacks and the
    installed Python code are trusted, as with the existing sandbox adapter.
    """
    def __init__(self, grants, *, max_calls, max_argument_bytes=65536,
                 max_output_bytes=65536):
        if type(grants) is not tuple or not 0 < len(grants) <= 32:
            raise ValueError('immutable nonempty host grants required')
        for limit, ceiling in ((max_calls, 1000), (max_argument_bytes, 1048576),
                               (max_output_bytes, 1048576)):
            if type(limit) is not int or not 0 < limit <= ceiling:
                raise ValueError('invalid governed tool limit')
        self._grants = {}
        self._schemas = []
        for grant in grants:
            if (type(grant) is not ToolGrant
                    or type(grant.name) is not str
                    or not re.fullmatch(r'governed_[a-z][a-z0-9_]{0,54}', grant.name)
                    or grant.name in self._grants
                    or type(grant.description) is not str or not grant.description
                    or len(grant.description) > 4096
                    or type(grant.parameters) is not dict
                    or grant.parameters.get('type') != 'object'
                    or not callable(grant.authorize) or not callable(grant.handler)):
                raise ValueError('invalid host tool grant')
            schema = dict(type='function', function=dict(name=grant.name,
                description=grant.description, parameters=grant.parameters))
            # Freeze caller-owned schema containers, reject non-JSON metadata.
            self._schemas.append(json.loads(json.dumps(schema, allow_nan=False)))
            self._grants[grant.name] = grant
        self._max_calls = max_calls
        self._max_argument_bytes = max_argument_bytes
        self._max_output_bytes = max_output_bytes
        self._used = 0
        self._closed = False
        self._lock = threading.Lock()

    def schemas(self):
        return copy.deepcopy(self._schemas)

    def permits(self, name, arguments):
        try:
            grant = self._grants.get(name)
            return (not self._closed and grant is not None
                    and _permits(grant, _arguments(arguments, self._max_argument_bytes)))
        except Exception:
            return False

    def execute(self, name, arguments):
        if not self._lock.acquire(blocking=False):
            return 'blocked: governed adapter busy'
        try:
            if self._closed or self._used >= self._max_calls:
                return 'blocked: governed grant exhausted or closed'
            # Recheck after the Agent gate; a schema or event is not authority.
            try:
                args = _arguments(arguments, self._max_argument_bytes)
            except Exception:
                return 'blocked: tool or arguments outside host grant'
            if not self.permits(name, args):
                return 'blocked: tool or arguments outside host grant'
            self._used += 1
            try:
                result = self._grants[name].handler(args)
                if type(result) is not str:
                    raise ValueError('host result must be text')
                data = result.encode('utf-8')
                if len(data) > self._max_output_bytes:
                    marker = b'\n[host result truncated]'[:self._max_output_bytes]
                    prefix = data[:self._max_output_bytes - len(marker)]
                    return prefix.decode('utf-8', errors='ignore') + marker.decode('ascii')
                return result
            except Exception:
                self._closed = True
                return 'error: governed effect failed; adapter closed'
            except BaseException:
                self._closed = True
                raise
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            self._closed = True
