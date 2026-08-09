"""Presentation and comparison layer for fluent DuckDB transformation chains.

This module owns everything a chain shows on the console: snapshot
comparison, cell formatting, Rich table construction, and the elapsed
progress line. Transform classes stay free of rendering concerns and only
hand snapshots and titles to :class:`ChainReporter`.

Formatting rules:

- ``Δ`` appears only for numeric differences (``10 ――(Δ +3)――→ 13``).
- Categorical changes render as a plain pair (``VARCHAR → BIGINT``).
- Unchanged values collapse to a single value instead of ``x → x``.
- ``—`` always means "not applicable / not captured", never "no change".
"""

from __future__ import annotations

import textwrap
import threading
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
from typing import Any

from rich import box
from rich.cells import cell_len
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

# ============================================================================
# Snapshot comparison
# ============================================================================


def compare_snapshots(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    """Diff two operation snapshots into a table/column comparison record."""

    before_tables = before.get("tables", {})
    after_tables = after.get("tables", {})
    comparison: dict[str, Any] = {"tables": {}}
    for table in dict.fromkeys((*before_tables, *after_tables)):
        old = before_tables.get(table, {"exists": False})
        new = after_tables.get(table, {"exists": False})
        if not old.get("exists") or not new.get("exists"):
            state = (
                "created"
                if new.get("exists")
                else "removed"
                if old.get("exists")
                else "missing"
            )
            comparison["tables"][table] = {"state": state}
            continue
        old_schema = dict(old.get("schema", ()))
        new_schema = dict(new.get("schema", ()))
        columns_added = tuple(column for column in new_schema if column not in old_schema)
        columns_removed = tuple(column for column in old_schema if column not in new_schema)
        type_changes = {
            column: {"before": old_schema[column], "after": new_schema[column]}
            for column in old_schema.keys() & new_schema.keys()
            if old_schema[column] != new_schema[column]
        }
        column_comparison: dict[str, Any] = {}
        old_profiles = old.get("target_columns", {})
        new_profiles = new.get("target_columns", {})
        for column in dict.fromkeys((*old_profiles, *new_profiles)):
            old_profile = old_profiles.get(column, {"exists": False})
            new_profile = new_profiles.get(column, {"exists": False})
            if not old_profile.get("exists") or not new_profile.get("exists"):
                state = (
                    "created"
                    if new_profile.get("exists")
                    else "removed"
                    if old_profile.get("exists")
                    else "missing"
                )
                column_comparison[column] = {"state": state}
                continue
            column_comparison[column] = {
                "state": "retained",
                "type_before": old_profile.get("type"),
                "type_after": new_profile.get("type"),
                "null_count_before": old_profile.get("null_count"),
                "null_count_after": new_profile.get("null_count"),
                "null_percentage_before": old_profile.get("null_percentage"),
                "null_percentage_after": new_profile.get("null_percentage"),
                "approx_unique_before": old_profile.get("approx_unique"),
                "approx_unique_after": new_profile.get("approx_unique"),
                "min_before": old_profile.get("min"),
                "min_after": new_profile.get("min"),
                "max_before": old_profile.get("max"),
                "max_after": new_profile.get("max"),
                "content_changed": (
                    old_profile.get("value_fingerprint") != new_profile.get("value_fingerprint")
                    if "value_fingerprint" in old_profile and "value_fingerprint" in new_profile
                    else None
                ),
            }
        old_rows = old.get("row_count")
        new_rows = new.get("row_count")
        comparison["tables"][table] = {
            "state": "retained",
            "row_count_before": old_rows,
            "row_count_after": new_rows,
            "row_count_delta": (
                new_rows - old_rows
                if isinstance(old_rows, int) and isinstance(new_rows, int)
                else None
            ),
            "column_count_before": old.get("column_count"),
            "column_count_after": new.get("column_count"),
            "columns_added": columns_added,
            "columns_removed": columns_removed,
            "type_changes": type_changes,
            "target_columns": column_comparison,
        }
    return comparison


# ============================================================================
# Value formatting
# ============================================================================


def is_gone(state: str) -> bool:
    """Whether a table or column no longer exists once the step has run.

    Its metric cells render as ``—``: the State column already carries the
    whole story, and a half transition like ``650,419 → —`` reads as data.
    """

    return state in {"removed", "missing"}


def is_new(state: str) -> bool:
    """Whether a table or column exists only after the step.

    There is nothing to transition from, so its metric cells show the new
    value alone rather than ``— → 650,419``.
    """

    return state == "created"


def is_string_type(type_name: Any) -> bool:
    normalized = str(type_name or "").strip().upper()
    return normalized.startswith(("VARCHAR", "CHAR", "TEXT", "STRING"))


def format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def format_percentage(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.2f}%"


def format_nullity(count: Any, percentage: Any) -> str:
    if count is None:
        return "—"
    return f"{format_value(count)} ({format_percentage(percentage)})"


def format_elapsed(seconds: float) -> str:
    elapsed = max(0, int(seconds))
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_scope_value(value: Any) -> str:
    if value == "all":
        return "all"
    if not value:
        return "—"
    if isinstance(value, str):
        return value
    return ", ".join(str(item) for item in value)


def format_profile_range(profile: Mapping[str, Any] | None) -> str | None:
    if (
        not profile
        or not profile.get("exists")
        or is_string_type(profile.get("type"))
        or (profile.get("min") is None and profile.get("max") is None)
    ):
        return None
    return f"[{format_value(profile.get('min'))}, {format_value(profile.get('max'))}]"


# Cells are built as Text, never as markup strings: a value that happens to
# look like "[bold]" would otherwise be parsed as a tag and vanish.
#
# One colour per fate, applied to the whole cell so a row reads at a glance.
CREATED = "green"
REMOVED = "red"
CHANGED = "blue"
NEUTRAL = "white"  # everything that stayed as it was

ABSENT = "—"
BANNER = "═"  # the full-width rule that opens each step
BANNER_STYLE = "dim"

_STATE_STYLES = {
    "retained": NEUTRAL,
    "created": CREATED,
    "removed": REMOVED,
    "missing": REMOVED,
}


def absent_cell(style: str = NEUTRAL) -> Text:
    return Text(ABSENT, style=style)


def state_cell(state: str) -> Text:
    return Text(state, style=_STATE_STYLES.get(state, NEUTRAL))


def numeric_cell(before: Any, after: Any) -> Text:
    """Render a numeric metric: single value when unchanged, Δ when it moved."""

    if before is None and after is None:
        return absent_cell()
    if before == after:
        return Text(format_value(after), style=NEUTRAL)
    if isinstance(before, int) and isinstance(after, int):
        moved = f"{format_value(before)} ――(Δ {after - before:+,})――→ {format_value(after)}"
    else:
        moved = f"{format_value(before)} → {format_value(after)}"
    return Text(moved, style=CHANGED)


def pair_cell(before: Any, after: Any) -> Text:
    """Render a categorical value: single when unchanged, plain pair otherwise."""

    if before is None and after is None:
        return absent_cell()
    if before == after:
        return Text(format_value(after), style=NEUTRAL)
    return Text(f"{format_value(before)} → {format_value(after)}", style=CHANGED)


def nullity_cell(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
) -> Text:
    old = before or {}
    new = after or {}
    old_count, new_count = old.get("null_count"), new.get("null_count")
    old_pct, new_pct = old.get("null_percentage"), new.get("null_percentage")
    if old_count is None and new_count is None:
        return absent_cell()
    old_text = format_nullity(old_count, old_pct)
    new_text = format_nullity(new_count, new_pct)
    if old_count == new_count and old_pct == new_pct:
        return Text(new_text if new_count is not None else old_text, style=NEUTRAL)
    if isinstance(old_count, int) and isinstance(new_count, int):
        percentage_delta = (
            f"{float(new_pct) - float(old_pct):+.2f} pp"
            if old_pct is not None and new_pct is not None
            else ABSENT
        )
        moved = (
            f"{old_text} ――(Δ {new_count - old_count:+,}; {percentage_delta})――→ {new_text}"
        )
    else:
        moved = f"{old_text} → {new_text}"
    return Text(moved, style=CHANGED)


def transition_cell(
    state: str,
    before: Any,
    after: Any,
    *,
    pair: Callable[[Any, Any], Text] = numeric_cell,
    single: Callable[[Any], str] = format_value,
) -> Text:
    """Render one metric cell according to what survived the step.

    A relation that is gone reports nothing, a new one reports its value
    alone, and a retained one reports the transition via ``pair``.
    """

    if is_gone(state):
        return absent_cell(REMOVED)
    if is_new(state):
        return Text(single(after) or ABSENT, style=CREATED)
    return pair(before, after)


def content_cell(changed: Any, state: str = "retained") -> Text:
    if changed is None:
        return absent_cell(_STATE_STYLES.get(state, NEUTRAL))
    if changed:
        return Text("changed", style=CHANGED)
    return Text("same", style=NEUTRAL)


def schema_cell(values: Mapping[str, Any]) -> Text:
    cell = Text()
    for name in values.get("columns_added", ()):
        cell.append_text(Text.assemble(("+ ", CREATED), name, "; "))
    for name in values.get("columns_removed", ()):
        cell.append_text(Text.assemble(("- ", REMOVED), name, "; "))
    for name, change in values.get("type_changes", {}).items():
        cell.append(f"{name}: ")
        cell.append_text(pair_cell(change["before"], change["after"]))
        cell.append("; ")
    if not cell.plain:
        return Text("none", style=NEUTRAL)
    return cell[:-2]


def snapshot_status(snapshot: Mapping[str, Any]) -> str:
    if snapshot.get("error"):
        return f"Error: {snapshot['error']}"
    if not snapshot.get("database_exists"):
        return f"Missing: {snapshot.get('database', 'database')}"
    return "ready"


def first_line(value: Any) -> str:
    return str(value).splitlines()[0]


# ============================================================================
# Console reporter
# ============================================================================


class ChainReporter:
    """Best-effort console renderer for chain steps.

    Console failures must never turn a successful transform into a failure:
    every public method traps rendering errors and disables further output.
    """

    def __init__(self, *, progress_interval: float = 1.0, color: bool | None = None) -> None:
        self._progress_interval = float(progress_interval)
        # None follows Rich's own detection, which honours FORCE_COLOR and
        # NO_COLOR. False suppresses every escape sequence, not just colour,
        # so a redirected log stays plain text.
        self._console = Console() if color is None else Console(force_terminal=color)
        self._enabled = True
        self._progress_lock = threading.RLock()
        self._progress_stop: threading.Event | None = None
        self._progress_thread: threading.Thread | None = None
        self._progress_started: float | None = None
        self._progress_label: str | None = None
        self._progress_operation: str | None = None
        self._progress_status: str | None = None
        self._progress_line_width = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self) -> None:
        if not self._enabled:
            return
        self._enabled = False
        self.stop_progress()

    # ------------------------------------------------------------------
    # Emission
    # ------------------------------------------------------------------

    #: Scope labels naming something the step brings into existence.
    PRODUCED_FIELDS = frozenset({"tmp", "out", "dest"})

    def emit_scope(
        self,
        title: str,
        fields: Sequence[tuple[str, str]],
        *,
        desc: str | None = None,
    ) -> None:
        """Open a step with a full-width banner, its intent, and its scope.

        The banner is the boundary between steps, so no extra separator is
        needed around the result tables that follow. ``fields`` are rendered
        one ``key: value`` per line, with the keys aligned.
        """

        lines: list[Text] = [
            Text(BANNER * self._console.width, style=BANNER_STYLE),
            Text(title, style="bold cyan"),
        ]
        if desc:
            lines.append(Text.assemble("  ", (f'"{desc}"', "italic")))

        width = max((len(key) for key, _ in fields), default=0)
        for key, value in fields:
            label = "  " + f"{key}:".ljust(width + 2)
            style = CREATED if key in self.PRODUCED_FIELDS else NEUTRAL
            # Wrap by hand so a long path continues under its own value
            # column instead of restarting at the left margin.
            room = max(20, self._console.width - len(label))
            chunks = textwrap.wrap(
                value,
                room,
                break_long_words=True,
                break_on_hyphens=False,
            ) or [""]
            lines.append(Text.assemble((label, NEUTRAL), (chunks[0], style)))
            lines.extend(
                Text.assemble((" " * len(label), NEUTRAL), (chunk, style))
                for chunk in chunks[1:]
            )
        self._emit(Group(*lines))

    def emit_summary(
        self,
        title: str,
        snapshot: Mapping[str, Any],
    ) -> None:
        report = self._new_report(title)
        report.add_column("Table", overflow="fold")
        report.add_column("Column", overflow="fold")
        report.add_column("Type", overflow="fold")
        report.add_column("Rows", justify="right")
        report.add_column("Nulls", justify="right")
        report.add_column("Approx unique", justify="right")
        report.add_column("Range", overflow="fold")
        for table, values in snapshot.get("tables", {}).items():
            rows = Text(format_value(values.get("row_count")), style=NEUTRAL)
            profiles = values.get("target_columns", {})
            if not profiles:
                report.add_row(
                    Text(table, style=NEUTRAL),
                    absent_cell(),
                    absent_cell(),
                    rows,
                    absent_cell(),
                    absent_cell(),
                    absent_cell(),
                )
                continue
            for column, profile in profiles.items():
                value_range = format_profile_range(profile)
                report.add_row(
                    Text(table, style=NEUTRAL),
                    Text(column, style=NEUTRAL),
                    Text(format_value(profile.get("type")), style=NEUTRAL),
                    rows,
                    Text(
                        format_nullity(
                            profile.get("null_count"),
                            profile.get("null_percentage"),
                        ),
                        style=NEUTRAL,
                    ),
                    Text(format_value(profile.get("approx_unique")), style=NEUTRAL),
                    Text(value_range, style=NEUTRAL) if value_range else absent_cell(),
                )
        self._emit(report)

    def emit_comparison(
        self,
        title: str,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        comparison: Mapping[str, Any],
    ) -> None:
        tables_report = self._new_report(f"{title} · TABLES")
        for heading in ("Table", "State", "Rows", "Columns", "Schema"):
            tables_report.add_column(heading, overflow="fold")

        before_tables = before.get("tables", {})
        after_tables = after.get("tables", {})
        table_comparisons = comparison.get("tables", {})
        column_rows: list[dict[str, str]] = []
        if not table_comparisons:
            tables_report.add_row(
                Text("database", style=NEUTRAL),
                pair_cell(snapshot_status(before), snapshot_status(after)),
                absent_cell(),
                absent_cell(),
                absent_cell(),
            )
        for table, values in table_comparisons.items():
            old_table = before_tables.get(table, {"exists": False})
            new_table = after_tables.get(table, {"exists": False})
            state = str(values["state"])
            tables_report.add_row(
                Text(table, style=_STATE_STYLES.get(state, NEUTRAL)),
                state_cell(state),
                transition_cell(
                    state,
                    old_table.get("row_count"),
                    new_table.get("row_count"),
                ),
                transition_cell(
                    state,
                    old_table.get("column_count"),
                    new_table.get("column_count"),
                ),
                schema_cell(values) if state == "retained" else absent_cell(
                    _STATE_STYLES.get(state, NEUTRAL)
                ),
            )
            old_profiles = old_table.get("target_columns", {})
            new_profiles = new_table.get("target_columns", {})
            for column in dict.fromkeys((*old_profiles, *new_profiles)):
                column_values = values.get("target_columns", {}).get(column, {})
                column_state = str(
                    column_values.get("state", state if state != "retained" else "—")
                )
                old_profile = old_profiles.get(column) or {}
                new_profile = new_profiles.get(column) or {}
                column_rows.append(
                    {
                        "table": Text(table, style=_STATE_STYLES.get(column_state, NEUTRAL)),
                        "column": Text(column, style=_STATE_STYLES.get(column_state, NEUTRAL)),
                        "state": state_cell(column_state),
                        "type": transition_cell(
                            column_state,
                            old_profile.get("type"),
                            new_profile.get("type"),
                            pair=pair_cell,
                        ),
                        "nullity": transition_cell(
                            column_state,
                            old_profile,
                            new_profile,
                            pair=nullity_cell,
                            single=lambda profile: format_nullity(
                                profile.get("null_count"),
                                profile.get("null_percentage"),
                            ),
                        ),
                        "unique": transition_cell(
                            column_state,
                            old_profile.get("approx_unique"),
                            new_profile.get("approx_unique"),
                        ),
                        "range": transition_cell(
                            column_state,
                            old_profile,
                            new_profile,
                            pair=lambda old, new: pair_cell(
                                format_profile_range(old),
                                format_profile_range(new),
                            ),
                            single=lambda profile: format_profile_range(profile) or "—",
                        ),
                        "content": content_cell(
                            column_values.get("content_changed"),
                            column_state,
                        ),
                    }
                )
        self._emit(tables_report)
        if not column_rows:
            return

        quality_report = self._new_report(f"{title} · COLUMNS · QUALITY")
        for heading in ("Table", "Column", "State", "Type", "Nullity"):
            quality_report.add_column(heading, overflow="fold")
        for row in column_rows:
            quality_report.add_row(
                row["table"],
                row["column"],
                row["state"],
                row["type"],
                row["nullity"],
            )
        self._emit(quality_report)

        distribution_report = self._new_report(f"{title} · COLUMNS · DISTRIBUTION")
        for heading in ("Table", "Column", "Approx unique", "Range", "Content"):
            distribution_report.add_column(heading, overflow="fold")
        for row in column_rows:
            distribution_report.add_row(
                row["table"],
                row["column"],
                row["unique"],
                row["range"],
                row["content"],
            )
        self._emit(distribution_report)

    def emit_error(self, title: str, error: Exception) -> None:
        report = Table(
            title=Text(title, style="bold red"),
            box=box.ROUNDED,
            show_header=False,
        )
        report.add_column("Field", style="bold")
        report.add_column("Value", overflow="fold")
        report.add_row("Exception", type(error).__name__)
        report.add_row("Message", first_line(error))
        self._emit(report)

    # ------------------------------------------------------------------
    # Progress line
    # ------------------------------------------------------------------

    def start_progress(self, step_label: str, operation: str, status: str) -> None:
        if not self._enabled:
            return
        stop = threading.Event()
        self._progress_stop = stop
        self._progress_started = perf_counter()
        self._progress_label = step_label
        self._progress_operation = operation
        self._progress_status = status

        def refresh_progress() -> None:
            while not stop.wait(self._progress_interval):
                self._write_progress_line()

        progress_thread = threading.Thread(
            target=refresh_progress,
            name=f"kkbox-{step_label}-{operation}-progress",
            daemon=True,
        )
        self._progress_thread = progress_thread
        try:
            self._write_progress_line()
            progress_thread.start()
        except Exception:  # noqa: BLE001
            self.disable()

    def update_progress(self, status: str) -> None:
        if self._progress_thread is None:
            return
        self._progress_status = status
        self._write_progress_line()

    def finish_progress(self, status: str) -> None:
        stop = self._progress_stop
        progress_thread = self._progress_thread
        if stop is None or progress_thread is None:
            return
        stop.set()
        if progress_thread.is_alive():
            progress_thread.join()
        self._progress_status = status
        try:
            self._write_progress_line(final=True)
        except Exception:  # noqa: BLE001
            self._enabled = False
        finally:
            self._clear_progress_state()

    def stop_progress(self) -> None:
        stop = self._progress_stop
        progress_thread = self._progress_thread
        if stop is None or progress_thread is None:
            return
        stop.set()
        if progress_thread.is_alive() and progress_thread is not threading.current_thread():
            progress_thread.join()
        try:
            with self._progress_lock:
                self._clear_progress_line()
                self._console.file.write("\n")
                self._console.file.flush()
        except Exception:  # noqa: BLE001
            self._enabled = False
        finally:
            self._clear_progress_state()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _new_report(self, title: str) -> Table:
        return Table(
            title=Text(title, style="bold cyan"),
            box=box.ROUNDED,
            header_style="bold",
            min_width=min(self._console.width, cell_len(title) + 4),
        )

    def _emit(self, renderable: Any) -> None:
        if not self._enabled:
            return
        try:
            with self._progress_lock:
                progress_active = self._progress_thread is not None
                if progress_active:
                    self._clear_progress_line()
                self._console.print(renderable)
                if progress_active:
                    self._write_progress_line_locked()
        except Exception:  # noqa: BLE001
            self.disable()

    def _write_progress_line(self, *, final: bool = False) -> None:
        if not self._enabled:
            return
        try:
            with self._progress_lock:
                self._write_progress_line_locked(final=final)
        except Exception:  # noqa: BLE001
            self.disable()

    def _write_progress_line_locked(self, *, final: bool = False) -> None:
        if self._progress_started is None:
            return
        elapsed = perf_counter() - self._progress_started
        title = f"{self._progress_label} · {self._progress_operation}"
        if final:
            title = f"{title} · END"
        line = f"{title} │ {self._progress_status} │ elapsed {format_elapsed(elapsed)}"
        width = cell_len(line)
        padding = " " * max(0, self._progress_line_width - width)
        self._console.file.write(f"\r{line}{padding}")
        if final:
            self._console.file.write("\n")
        self._console.file.flush()
        self._progress_line_width = width

    def _clear_progress_line(self) -> None:
        self._console.file.write(f"\r{' ' * self._progress_line_width}\r")
        self._console.file.flush()

    def _clear_progress_state(self) -> None:
        self._progress_stop = None
        self._progress_thread = None
        self._progress_started = None
        self._progress_label = None
        self._progress_operation = None
        self._progress_status = None
        self._progress_line_width = 0


__all__ = [
    "ChainReporter",
    "absent_cell",
    "compare_snapshots",
    "content_cell",
    "first_line",
    "format_elapsed",
    "format_nullity",
    "format_percentage",
    "format_profile_range",
    "format_scope_value",
    "format_value",
    "is_gone",
    "is_new",
    "is_string_type",
    "nullity_cell",
    "numeric_cell",
    "pair_cell",
    "schema_cell",
    "snapshot_status",
    "state_cell",
    "transition_cell",
]
