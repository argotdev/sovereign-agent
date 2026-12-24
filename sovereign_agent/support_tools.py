"""The support agent's tools. They read and write local files in `demo_data/` and `data/`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

from .tools import tool

DEMO = Path("demo_data")
TICKETS = Path("data/tickets.jsonl")


@tool
def lookup_order(order_id: Annotated[str, "Order ID, for example A1001"]) -> dict:
    """Get an order's status, items and tracking number from the order system."""
    orders = json.loads((DEMO / "orders.json").read_text())
    key = re.sub(r"[^A-Z0-9]", "", order_id.upper())  # "a-1001" and "A 1001" are the same order
    if key not in orders:
        raise LookupError(f"there is no order with ID {order_id}")
    return orders[key]


@tool
def search_help_center(query: Annotated[str, "What the customer wants to know"]) -> str:
    """Search the help center for store policy: returns, shipping, warranty."""
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 3}
    articles = [p.read_text() for p in sorted((DEMO / "help_center").glob("*.md"))]
    best = max(articles, key=lambda text: sum(text.lower().count(w) for w in words))
    if not any(w in best.lower() for w in words):
        return "No help center article covers this."
    return best


@tool
def open_ticket(summary: Annotated[str, "One sentence describing the problem"]) -> dict:
    """Hand the conversation to a human. Use this when the customer asks for a person, or when the help center has no answer."""
    TICKETS.parent.mkdir(exist_ok=True)
    count = len(TICKETS.read_text().splitlines()) if TICKETS.exists() else 0
    ticket = {"ticket_id": f"T-{1001 + count}", "summary": summary}
    with TICKETS.open("a") as f:
        f.write(json.dumps(ticket) + "\n")
    return ticket | {"note": "A person will reply by email within one business day."}
