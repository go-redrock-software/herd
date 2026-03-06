"""
TUI dashboard for monitoring a llama-swap server.

Uses Textual for the terminal UI and httpx for async HTTP communication.
Provides real-time model status, active model details, and streaming logs.
"""

import asyncio
import os
import re
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Footer, Input, RichLog, Static


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "-"
    if size_bytes >= 1 << 30:
        return f"{size_bytes / (1 << 30):.1f}G"
    if size_bytes >= 1 << 20:
        return f"{size_bytes / (1 << 20):.0f}M"
    return f"{size_bytes / (1 << 10):.0f}K"


def _fmt_ctx(ctx: int) -> str:
    if ctx >= 1024:
        return f"{ctx // 1024}K"
    return str(ctx)


def _fmt_uptime(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s:02d}s"
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    return f"{h}h {m:02d}m"


TOK_S_PATTERN = re.compile(
    r"pp\s+([\d.]+)\s*t/s.*?tg\s+([\d.]+)\s*t/s"
)

REQUEST_PATTERN = re.compile(
    r"(POST|GET)\s+/v1/(chat/completions|completions|embeddings)"
)

NOISE_PATTERN = re.compile(
    r"(GET|HEAD)\s+/(health|running|v1/models|logs/stream)"
    r"|/(health|running|logs/stream)\b"
)


# ---------------------------------------------------------------------------
# Custom Widgets
# ---------------------------------------------------------------------------

class ServerHeader(Static):
    """Top bar showing server name and health status."""

    server_healthy: reactive[bool] = reactive(False)
    clock_text: reactive[str] = reactive("")

    DEFAULT_CSS = """
    ServerHeader {
        dock: top;
        height: 1;
        background: $surface;
        color: $text;
        padding: 0 1;
    }
    """

    def render(self) -> str:
        dot = "[green]●[/green] Running" if self.server_healthy else "[red]●[/red] Stopped"
        return f"  [bold]llama-swap[/bold]                              Server: {dot}  {self.clock_text}"


class ModelListPanel(VerticalScroll):
    """Left panel showing all models grouped by category."""

    DEFAULT_CSS = """
    ModelListPanel {
        width: 1fr;
        min-width: 30;
        border-right: solid $surface-lighten-2;
        padding: 0;
    }
    ModelListPanel > .category-header {
        color: $text-muted;
        text-style: bold;
        padding: 0 1;
        margin-top: 1;
    }
    ModelListPanel > .model-row {
        padding: 0 1;
        height: 1;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._models = []
        self._running_model = None
        self._filter_text = ""

    def set_models(self, models: list, running_model: Optional[str] = None):
        self._models = models
        self._running_model = running_model
        self._rebuild()

    def set_filter(self, text: str):
        self._filter_text = text.lower().strip()
        self._rebuild()

    def _rebuild(self):
        self.remove_children()

        # Group by category
        by_cat: dict[str, list] = {}
        for m in self._models:
            if self._filter_text and self._filter_text not in m["id"].lower():
                continue
            by_cat.setdefault(m["category"], []).append(m)

        for cat in sorted(by_cat.keys()):
            self.mount(Static(f"  {cat.upper()}", classes="category-header"))
            for m in by_cat[cat]:
                mid = m["id"]
                state = m.get("state_str", "idle")
                is_loaded = (mid == self._running_model)

                if is_loaded:
                    icon = "[green]●[/green]"
                    label = f"{icon} {mid:<28} [green]loaded[/green]"
                elif state == "missing":
                    icon = "[red]✗[/red]"
                    label = f"{icon} {mid:<28} [red]missing[/red]"
                elif state == "disabled":
                    icon = "[dim]○[/dim]"
                    label = f"{icon} {mid:<28} [dim]disabled[/dim]"
                else:
                    icon = "[dim]○[/dim]"
                    label = f"{icon} {mid:<28} [dim]idle[/dim]"

                self.mount(Static(label, classes="model-row"))


class ActiveModelPanel(Widget):
    """Right panel showing details of the currently loaded model."""

    DEFAULT_CSS = """
    ActiveModelPanel {
        width: 1fr;
        padding: 1 2;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._info: dict = {}

    def set_info(self, info: dict):
        self._info = info
        self.refresh()

    def render(self) -> str:
        if not self._info or not self._info.get("name"):
            return (
                "[bold]ACTIVE MODEL[/bold]\n\n"
                "  [dim]No model loaded[/dim]"
            )

        i = self._info
        lines = [
            "[bold]ACTIVE MODEL[/bold]",
            "",
            f"  [bold]{i.get('name', '?')}[/bold] ({i.get('category', '?')})",
            "",
            f"  Size: {i.get('size', '-'):<10} Ctx: {i.get('ctx', '-')}",
            f"  GPU Layers: {i.get('gpu_layers', '-')}",
        ]

        flags = i.get("flags")
        if flags:
            lines.append(f"  Flags: {' '.join(flags)}")

        pp = i.get("pp_tok_s")
        tg = i.get("tg_tok_s")
        if pp is not None or tg is not None:
            pp_str = f"{pp:.1f}" if pp is not None else "-"
            tg_str = f"{tg:.1f}" if tg is not None else "-"
            lines.append(f"  Tok/s: pp {pp_str} | tg {tg_str}")

        uptime = i.get("uptime")
        if uptime is not None:
            lines.append(f"  Uptime: {_fmt_uptime(uptime)}")

        req_count = i.get("request_count")
        if req_count is not None:
            lines.append(f"  Requests served: {req_count}")

        return "\n".join(lines)


class FilterInput(Input):
    """Filter input bar that appears when / is pressed."""

    DEFAULT_CSS = """
    FilterInput {
        dock: top;
        display: none;
        height: 1;
        border: none;
        padding: 0 1;
        background: $surface;
    }
    FilterInput.visible {
        display: block;
    }
    """


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

class MonitorApp(App):
    """Textual TUI dashboard for monitoring a llama-swap server."""

    TITLE = "llama-swap monitor"

    DEFAULT_CSS = """
    Screen {
        background: $background;
    }
    #main-area {
        height: 1fr;
    }
    #left-panel {
        width: 40;
        min-width: 30;
    }
    #right-panel {
        width: 1fr;
    }
    #log-panel {
        height: 12;
        border-top: solid $surface-lighten-2;
        padding: 0 1;
    }
    #log-panel.collapsed {
        height: 3;
    }
    #log-header {
        height: 1;
        color: $text-muted;
        text-style: bold;
        padding: 0 0;
    }
    #copy-input {
        dock: bottom;
        display: none;
        height: 1;
        border: none;
        padding: 0 1;
        background: $surface;
    }
    #copy-input.visible {
        display: block;
    }
    """

    BINDINGS = [
        Binding("q", "quit_app", "Quit", show=True),
        Binding("u", "unload", "Unload", show=True),
        Binding("slash", "toggle_filter", "Filter", show=True, key_display="/"),
        Binding("l", "toggle_log", "Log", show=True),
        Binding("c", "copy_logs", "Copy Log", show=True),
        Binding("tab", "focus_next", "Next Panel", show=False),
    ]

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        registry_path: Optional[str] = None,
        server_pid: Optional[int] = None,
    ):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.registry_path = registry_path
        self.server_pid = server_pid

        # State
        self._registry_models: list[dict] = []
        self._running_model: Optional[str] = None
        self._model_loaded_at: Optional[float] = None
        self._request_count: int = 0
        self._pp_tok_s: Optional[float] = None
        self._tg_tok_s: Optional[float] = None
        self._log_expanded: bool = True
        self._filter_visible: bool = False
        self._log_lines: list[str] = []

    # -- Compose ---------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield ServerHeader(id="header")
        yield FilterInput(placeholder="Filter models...", id="filter-input")
        with Horizontal(id="main-area"):
            yield ModelListPanel(id="left-panel")
            yield ActiveModelPanel(id="right-panel")
        with Vertical(id="log-panel"):
            yield Static("  LOG", id="log-header")
            yield RichLog(id="log", highlight=True, markup=True, max_lines=1000)
        yield Input(placeholder="Lines to copy (number or 'all')...", id="copy-input")
        yield Footer()

    # -- Lifecycle -------------------------------------------------------------

    def on_mount(self) -> None:
        self._load_registry()
        self._update_model_list()
        self._log_line("Monitor started")

        # Start periodic polling
        self.set_interval(2.0, self._poll_health)
        self.set_interval(2.0, self._poll_running)
        self.set_interval(1.0, self._update_clock)

        # Start log streaming worker
        self._stream_logs()

    # -- Registry loading ------------------------------------------------------

    def _load_registry(self) -> None:
        """Load model metadata from the local registry file."""
        if not self.registry_path:
            return
        try:
            from lib.registry import Registry
            from lib.status import get_model_status, ModelState

            registry = Registry(Path(self.registry_path))
            statuses = get_model_status(registry)

            self._registry_models = []
            for s in statuses:
                model = registry.resolve(s["id"])
                state_str = s["state"].value  # "downloaded", "missing", "disabled"
                self._registry_models.append({
                    "id": s["id"],
                    "category": s["category"],
                    "ctx": s["ctx"],
                    "tags": s.get("tags", []),
                    "enabled": s["enabled"],
                    "state_str": state_str,
                    "size": s["size"],
                    "gpu_layers": model.get("gpu_layers", 99),
                    "flags": model.get("flags", []),
                })
        except Exception as e:
            self._log_line(f"[red]Failed to load registry: {e}[/red]")

    # -- Polling ---------------------------------------------------------------

    async def _poll_health(self) -> None:
        header = self.query_one("#header", ServerHeader)
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self.base_url}/health", timeout=3.0)
                header.server_healthy = resp.status_code == 200
        except Exception:
            header.server_healthy = False

    async def _poll_running(self) -> None:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self.base_url}/running", timeout=3.0)
                if resp.status_code != 200:
                    self._set_running_model(None)
                    return
                data = resp.json()
                running = data.get("running", [])
                if running:
                    model_name = running[0].get("name") or running[0].get("model", "")
                    if model_name != self._running_model:
                        self._set_running_model(model_name)
                else:
                    self._set_running_model(None)
        except Exception:
            pass

    def _set_running_model(self, name: Optional[str]) -> None:
        if name == self._running_model:
            return  # No change — skip expensive rebuild

        prev = self._running_model
        self._running_model = name

        if name and name != prev:
            self._model_loaded_at = time.time()
            self._request_count = 0
            self._pp_tok_s = None
            self._tg_tok_s = None
        elif not name:
            self._model_loaded_at = None

        self._update_model_list()
        self._update_active_panel()

    async def _update_clock(self) -> None:
        header = self.query_one("#header", ServerHeader)
        header.clock_text = datetime.now().strftime("%H:%M:%S")
        # Also refresh active panel uptime
        self._update_active_panel()

    # -- Log streaming ---------------------------------------------------------

    @work(exclusive=True, group="log-stream")
    async def _stream_logs(self) -> None:
        """Long-lived worker that streams log lines from the server."""
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    async with client.stream(
                        "GET",
                        f"{self.base_url}/logs/stream",
                        timeout=None,
                    ) as resp:
                        self._log_line("[dim]Connected to log stream[/dim]")
                        buffer = ""
                        async for chunk in resp.aiter_text():
                            buffer += chunk
                            while "\n" in buffer:
                                line, buffer = buffer.split("\n", 1)
                                line = line.strip()
                                if line:
                                    self._process_log_line(line)
            except httpx.ConnectError:
                self._log_line("[dim]Log stream disconnected, retrying...[/dim]")
            except Exception as e:
                self._log_line(f"[dim]Log stream error: {e}[/dim]")

            # Wait before reconnecting
            await asyncio.sleep(3.0)

    def _process_log_line(self, line: str) -> None:
        """Process a raw log line: display it and extract metrics."""
        # Skip health check / polling noise
        if NOISE_PATTERN.search(line):
            return

        # Parse tok/s from llama-server slot release lines
        tok_match = TOK_S_PATTERN.search(line)
        if tok_match:
            self._pp_tok_s = float(tok_match.group(1))
            self._tg_tok_s = float(tok_match.group(2))
            self._update_active_panel()

        # Count API requests
        req_match = REQUEST_PATTERN.search(line)
        if req_match:
            self._request_count += 1
            self._update_active_panel()

        self._log_line(line)

    # -- UI updates ------------------------------------------------------------

    def _log_line(self, text: str) -> None:
        """Write a timestamped line to the log panel."""
        try:
            log_widget = self.query_one("#log", RichLog)
            ts = datetime.now().strftime("%H:%M:%S")
            plain = f"{ts}  {text}"
            log_widget.write(f"[dim]{ts}[/dim]  {text}")
            self._log_lines.append(plain)
            if len(self._log_lines) > 1000:
                self._log_lines = self._log_lines[-1000:]
        except Exception:
            pass

    def _update_model_list(self) -> None:
        """Refresh the model list panel."""
        try:
            panel = self.query_one("#left-panel", ModelListPanel)
            panel.set_models(self._registry_models, self._running_model)
        except Exception:
            pass

    def _update_active_panel(self) -> None:
        """Refresh the active model detail panel."""
        try:
            panel = self.query_one("#right-panel", ActiveModelPanel)

            if not self._running_model:
                panel.set_info({})
                return

            info: dict = {"name": self._running_model}

            # Try to find metadata from registry
            for m in self._registry_models:
                if m["id"] == self._running_model:
                    info["category"] = m["category"]
                    info["size"] = _fmt_size(m["size"])
                    info["ctx"] = _fmt_ctx(m["ctx"])
                    info["gpu_layers"] = m["gpu_layers"]
                    info["flags"] = m["flags"]
                    break
            else:
                info["category"] = "unknown"

            if self._pp_tok_s is not None:
                info["pp_tok_s"] = self._pp_tok_s
            if self._tg_tok_s is not None:
                info["tg_tok_s"] = self._tg_tok_s

            if self._model_loaded_at is not None:
                info["uptime"] = time.time() - self._model_loaded_at

            info["request_count"] = self._request_count

            panel.set_info(info)
        except Exception:
            pass

    # -- Actions ---------------------------------------------------------------

    def action_quit_app(self) -> None:
        """Quit the app, optionally killing the managed server process."""
        if self.server_pid:
            try:
                self._log_line(f"Sending SIGTERM to server (PID {self.server_pid})...")
                os.kill(self.server_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception as e:
                self._log_line(f"[red]Failed to stop server: {e}[/red]")
        self.exit()

    @work(exclusive=True, group="unload")
    async def action_unload(self) -> None:
        """Send POST /models/unload to the server."""
        self._log_line("Unloading model...")
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.base_url}/models/unload", timeout=10.0
                )
                if resp.status_code == 200:
                    self._log_line("[green]Model unloaded[/green]")
                    self._set_running_model(None)
                else:
                    self._log_line(f"[red]Unload failed: {resp.status_code}[/red]")
        except Exception as e:
            self._log_line(f"[red]Unload error: {e}[/red]")

    def action_toggle_filter(self) -> None:
        """Toggle the model filter input bar."""
        filter_input = self.query_one("#filter-input", FilterInput)
        self._filter_visible = not self._filter_visible
        if self._filter_visible:
            filter_input.add_class("visible")
            filter_input.focus()
        else:
            filter_input.remove_class("visible")
            filter_input.value = ""
            panel = self.query_one("#left-panel", ModelListPanel)
            panel.set_filter("")

    def action_toggle_log(self) -> None:
        """Toggle log panel between expanded and collapsed."""
        log_panel = self.query_one("#log-panel")
        self._log_expanded = not self._log_expanded
        if self._log_expanded:
            log_panel.remove_class("collapsed")
        else:
            log_panel.add_class("collapsed")

    def action_copy_logs(self) -> None:
        """Show input to choose how many log lines to copy."""
        if not self._log_lines:
            self._log_line("[dim]No logs to copy[/dim]")
            return
        copy_input = self.query_one("#copy-input", Input)
        copy_input.add_class("visible")
        copy_input.value = ""
        copy_input.focus()

    def _do_copy(self, count_str: str) -> None:
        """Copy the requested number of recent log lines to clipboard."""
        count_str = count_str.strip().lower()
        if count_str == "all" or count_str == "":
            lines = self._log_lines
        else:
            try:
                n = int(count_str)
                lines = self._log_lines[-n:]
            except ValueError:
                self._log_line("[red]Enter a number or 'all'[/red]")
                return

        text = "\n".join(lines)
        try:
            import subprocess
            subprocess.run(["pbcopy"], input=text.encode(), check=True)
            self._log_line(f"[green]Copied {len(lines)} log lines to clipboard[/green]")
        except Exception:
            try:
                self.copy_to_clipboard(text)
                self._log_line(f"[green]Copied {len(lines)} log lines to clipboard[/green]")
            except Exception:
                self._log_line("[red]Failed to copy to clipboard[/red]")

    # -- Events ----------------------------------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        """Handle filter input changes."""
        if event.input.id == "filter-input":
            panel = self.query_one("#left-panel", ModelListPanel)
            panel.set_filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter on filter or copy input."""
        if event.input.id == "filter-input":
            self.action_toggle_filter()
        elif event.input.id == "copy-input":
            self._do_copy(event.value)
            copy_input = self.query_one("#copy-input", Input)
            copy_input.remove_class("visible")
            copy_input.value = ""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_monitor(
    base_url: str = "http://localhost:8080",
    registry_path: Optional[str] = None,
    server_pid: Optional[int] = None,
) -> None:
    """Launch the monitor TUI. Called from manage.py."""
    app = MonitorApp(
        base_url=base_url,
        registry_path=registry_path,
        server_pid=server_pid,
    )
    app.run()


if __name__ == "__main__":
    run_monitor()
