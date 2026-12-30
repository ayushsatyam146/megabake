"""Pure indentation-aware Python/CuTe source code writer.

Lives under ``backends/cuda/bodies/`` with zero internal dependencies so both
kernel body emitters (``bodies/*``) and codegen modules (``codegen/*``) share
one structured writer without violating layer boundaries.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterator, Sequence
from contextlib import contextmanager


class CodeWriter:
    """Imperative indentation-aware Python source builder with optional import
    and source-map line tracking."""

    def __init__(self, indent_unit: str = "    ", *, initial_level: int = 0) -> None:
        self._indent_unit = indent_unit
        self._level = initial_level
        self._lines: list[str] = []
        self._marks: dict[str, int] = {}
        self._imports: list[str] = []
        self._import_set: set[str] = set()
        self._runtime_imports: list[str] = []
        self._runtime_import_set: set[str] = set()

    @property
    def current_line(self) -> int:
        """1-based line number of the next line to be appended."""
        return len(self._lines) + 1

    @property
    def imports(self) -> tuple[str, ...]:
        return tuple(self._imports)

    @property
    def runtime_imports(self) -> tuple[str, ...]:
        return tuple(self._runtime_imports)

    def add_import(self, statement: str) -> None:
        """Register one top-level import statement (preserving first-seen order)."""
        cleaned = statement.strip()
        if cleaned and cleaned not in self._import_set:
            self._import_set.add(cleaned)
            self._imports.append(cleaned)

    def add_runtime_import(self, *symbols: str) -> None:
        """Register runtime primitive symbols to import from ``runtime.primitives``."""
        for sym in symbols:
            if sym and sym not in self._runtime_import_set:
                self._runtime_import_set.add(sym)
                self._runtime_imports.append(sym)

    def line(self, text: str = "") -> int:
        """Append one line at the current indentation level and return its 1-based line number."""
        lineno = self.current_line
        if text:
            self._lines.append(f"{self._indent_unit * self._level}{text}")
        else:
            self._lines.append("")
        return lineno

    def lines(self, items: Sequence[str]) -> None:
        for item in items:
            self.line(item)

    def raw_block(self, source: str) -> None:
        """Append a pre-formatted multi-line block indented to the current level."""
        prefix = self._indent_unit * self._level
        for raw in source.splitlines():
            self._lines.append(f"{prefix}{raw}" if raw else "")

    def raw_dedented(self, source: str) -> None:
        """Dedent ``source`` and append it indented to the current level."""
        if source:
            self.raw_block(textwrap.dedent(source))

    def render_with_header(self, header: CodeWriter) -> tuple[str, int]:
        """Prepend ``header`` to this writer and return ``(full_source, line_offset)``."""
        header_source = header.render()
        offset = header.current_line - 1
        return header_source + self.render(), offset

    def mark(self, name: str) -> int:
        """Record the current 1-based line number under ``name``."""
        lineno = self.current_line
        self._marks[name] = lineno
        return lineno

    def mark_line(self, name: str) -> int | None:
        return self._marks.get(name)

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        self.line(header)
        self._level += 1
        try:
            yield
        finally:
            self._level -= 1

    @contextmanager
    def indent(self, levels: int = 1) -> Iterator[None]:
        self._level += levels
        try:
            yield
        finally:
            self._level -= levels

    def render(self, *, trailing_newline: bool = True) -> str:
        text = "\n".join(self._lines)
        return (text + "\n") if trailing_newline else text


__all__ = ["CodeWriter"]
