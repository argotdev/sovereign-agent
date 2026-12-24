"""Tools: plain functions the agent may call.

A tool is defined once, with a name, a description and a JSON Schema. Each
model adapter converts that to its provider's format, so a tool doesn't change
when the model does.

Tools run in your process. A tool that calls an outside service sends data
there, the same as a model adapter does, so check where it goes.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, get_args, get_origin, get_type_hints

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema
    run: Callable[..., Any]


REGISTRY: dict[str, Tool] = {}


def tool(fn: Callable) -> Callable:
    """Register a function as a tool.

    The signature becomes the schema and the docstring the description:

        @tool
        def lookup_order(order_id: Annotated[str, "Order ID, like A1001"]) -> dict:
            "Get the status of an order."
    """
    hints = get_type_hints(fn, include_extras=True)
    properties, required = {}, []
    for name, param in inspect.signature(fn).parameters.items():
        hint, note = hints.get(name, str), None
        if get_origin(hint) is Annotated:
            hint, note = get_args(hint)[:2]
        properties[name] = {"type": JSON_TYPES.get(hint, "string")}
        if note:
            properties[name]["description"] = note
        if param.default is param.empty:
            required.append(name)
    schema = {"type": "object", "properties": properties, "required": required}
    REGISTRY[fn.__name__] = Tool(fn.__name__, inspect.getdoc(fn) or "", schema, fn)
    return fn


def call(tool: Tool, arguments: dict) -> tuple[str, bool]:
    """Run a tool. Returns (text for the model, ok).

    A failure is returned as text, not raised, so the model can read what went
    wrong and try again with better arguments.
    """
    try:
        result = tool.run(**arguments)
    except Exception as e:
        return f"error: {e}", False
    return (result if isinstance(result, str) else json.dumps(result)), True
