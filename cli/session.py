"""State shared between the REPL and the slash commands.

A slash command needs the agent, the console and the debug toggle. Passing one
session object means adding a command never changes another command's
signature - which is the §11 requirement that new commands must not require
touching existing ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from agent import Agent
from cli.console import DebugRenderer, QuietRenderer


@dataclass
class CLISession:
    """Everything a slash command may touch."""

    agent: Agent
    debug: bool = False
    should_exit: bool = False

    # The unsubscribe closures returned by EventBus.subscribe. Held so that
    # toggling /debug removes exactly the renderer it added, and nothing else.
    _detach_debug: Callable[[], None] | None = field(default=None, repr=False)
    _detach_quiet: Callable[[], None] | None = field(default=None, repr=False)

    def attach_quiet_renderer(self) -> None:
        """Always-on: surface warnings and errors even with /debug off."""
        if self._detach_quiet is None:
            self._detach_quiet = self.agent.bus.subscribe(QuietRenderer())

    def set_debug(self, enabled: bool) -> bool:
        """Turn the live trace on or off. Returns the new state."""
        if enabled and self._detach_debug is None:
            # Detach the quiet renderer while debug is on, or every warning
            # prints twice.
            if self._detach_quiet is not None:
                self._detach_quiet()
                self._detach_quiet = None
            self._detach_debug = self.agent.bus.subscribe(DebugRenderer())
        elif not enabled and self._detach_debug is not None:
            self._detach_debug()
            self._detach_debug = None
            self.attach_quiet_renderer()

        self.debug = enabled
        return self.debug
