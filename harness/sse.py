"""Minimal Server-Sent Events reader and writer, following the WHATWG HTML specification (section 9.2).

Only the parts needed here: `event` and `data` fields, comment lines, and dispatch on a blank line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_LINE_END = re.compile(r"\r\n|\n|\r")


@dataclass
class Event:
    event: str | None
    data: str


def parse(text: str) -> list[Event]:
    """Parse a complete SSE body into events. Events without a data field are dropped, as the spec says."""
    if text.startswith("﻿"):
        text = text[1:]
    events: list[Event] = []
    name: str | None = None
    data: list[str] = []
    for line in _LINE_END.split(text):
        if line == "":
            if data:
                events.append(Event(name, "\n".join(data)))
            name, data = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    if data:  # a body that ends without the final blank line; the spec discards this, providers do not rely on it
        events.append(Event(name, "\n".join(data)))
    return events


def serialize(events: list[Event], newline: str = "\n") -> str:
    out = []
    for e in events:
        if e.event is not None:
            out.append(f"event: {e.event}{newline}")
        for line in e.data.split("\n"):
            out.append(f"data: {line}{newline}")
        out.append(newline)
    return "".join(out)
