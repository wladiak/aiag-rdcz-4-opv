"""First-run / `/config` setup wizard (CLAUDE.md §8.1).

The repo ships with NO config: `config/llm_providers.json` and `.env` do not
exist until this runs. On first launch the CLI detects that and calls
`run_wizard()`; `/config` calls the same function again later.

>> HOW AN INTERACTIVE WIZARD LIVES IN `agent/` WITHOUT BREAKING §2.
>> §8.1 says the wizard belongs in agent/, and §2 says agent/ must never
>> import cli/ or contain CLI-specific code. Those look contradictory - asking
>> questions IS user interaction - and the resolution is that this module
>> defines WHAT to ask and WHAT to write, while the host supplies HOW to ask.
>>
>> That is the WizardIO protocol below: four callables the host implements. The
>> CLI implements them with rich prompts; a web setup page would implement them
>> with form fields and get the identical sequence of questions, validation and
>> file writes. A test implements them with a scripted list of answers, which
>> is how this is testable at all.
>>
>> The rule generalises beyond this file: when core logic needs interaction,
>> inject the interaction, do not import the interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agent.config import (
    AGENT_ROLES,
    LLM_PROVIDERS_EXAMPLE_PATH,
    LLM_PROVIDERS_PATH,
    MCP_SERVERS_EXAMPLE_PATH,
    MCP_SERVERS_PATH,
    ROLE_DESCRIPTIONS,
    read_json,
    resolve_secret,
    write_env_var,
    write_json,
)
from agent.llm.base import ProviderSpec
from agent.llm.provider_registry import PROVIDER_TYPES, ProviderRegistry


@dataclass
class Choice:
    """One selectable option, with enough text to explain itself."""

    value: str
    label: str
    detail: str = ""
    recommended: bool = False


class WizardIO(Protocol):
    """What the host must provide for the wizard to talk to a human."""

    def say(self, message: str) -> None:
        """Show informational text."""

    def ask(self, question: str, default: str = "") -> str:
        """Ask for a line of text. Empty input means accept the default."""

    def secret(self, question: str) -> str:
        """Ask for a credential. The host must not echo it to the screen."""

    def choose(self, question: str, choices: list[Choice]) -> str:
        """Ask the user to pick one option; returns the chosen `value`."""

    def confirm(self, question: str, default: bool = True) -> bool:
        """Ask a yes/no question."""


def run_wizard(io: WizardIO, *, registry: ProviderRegistry | None = None) -> ProviderRegistry:
    """Ask the questions, write the files, return a reloaded registry.

    Idempotent and re-runnable: existing settings become the defaults, so
    running /config to change one thing does not mean retyping everything.
    """
    io.say("── Agent setup ──────────────────────────────────────────────")
    io.say(
        "Configuring which LLM provider each part of the agent uses, and the "
        "credentials they need.\nKeys are written to .env (gitignored); "
        "everything else to config/llm_providers.json.\n"
    )

    catalogue = _provider_catalogue()
    current = read_json(LLM_PROVIDERS_PATH)
    current_providers: dict[str, dict] = dict(current.get("providers") or {})
    current_roles: dict[str, dict] = dict(current.get("roles") or {})

    configured: dict[str, dict] = {}

    for name, template in catalogue.items():
        entry = _configure_provider(io, name, template, current_providers.get(name, {}))
        if entry is not None:
            configured[name] = entry

    if not configured:
        io.say(
            "\nNo providers were configured. The agent cannot answer anything "
            "without at least one - re-run /config when you have a key.\n"
        )

    roles = _assign_roles(io, configured, current_roles)

    write_json(LLM_PROVIDERS_PATH, {"providers": configured, "roles": roles})
    io.say(f"\nWrote {LLM_PROVIDERS_PATH.relative_to(LLM_PROVIDERS_PATH.parents[1])}")

    _ensure_mcp_config(io)

    target = registry or ProviderRegistry()
    target.reload()

    io.say("\nProviders now available:")
    for line in target.describe():
        io.say(f"  {line}")
    io.say("")

    return target


# -- per-provider questions -------------------------------------------------


def _configure_provider(
    io: WizardIO, name: str, template: dict, existing: dict
) -> dict | None:
    """Ask about one provider. Returns its config entry, or None to skip it."""
    spec = ProviderSpec.from_json(name, {**template, **existing})
    provider_type = str(existing.get("type", template.get("type", name)))

    if provider_type not in PROVIDER_TYPES:
        return None

    # Default the prompt to "yes" only if it is already on, so a re-run does
    # not quietly re-enable something the user turned off.
    already_on = bool(existing.get("enabled", False))
    label = _provider_label(name, spec)

    if not io.confirm(f"\nUse {label}?", default=already_on):
        # Keep the entry but disabled, rather than deleting it. The user's
        # model choice and base_url survive, so turning it back on later is one
        # answer instead of a re-typed configuration.
        entry = {**template, **existing, "enabled": False}
        return entry

    entry: dict = {**template, **existing, "enabled": True, "type": provider_type}

    # -- credentials -------------------------------------------------------
    env_var = entry.get("api_key_env")
    if env_var:
        have = resolve_secret(env_var)
        if have:
            io.say(f"  {env_var} is already set ({_mask(have)}).")
            if io.confirm("  Replace it?", default=False):
                _prompt_for_key(io, env_var)
        else:
            _prompt_for_key(io, env_var)

    # -- local endpoint ----------------------------------------------------
    if provider_type == "ollama":
        entry["base_url"] = io.ask(
            "  Ollama base URL", default=str(entry.get("base_url") or "http://localhost:11434")
        )

    if provider_type == "huggingface":
        io.say(
            "  Note: the local Hugging Face provider cannot call tools. Assign "
            "it to supervisor or presenter only - see agent/llm/huggingface_local.py."
        )
        entry["quantization"] = io.choose(
            "  Quantisation",
            [
                Choice("none", "none (bf16)", "~2 GB per billion params; fine to ~8B on 24 GB"),
                Choice("4bit", "4-bit (nf4)", "~0.6 GB per billion params; needed above ~13B"),
                Choice("8bit", "8-bit", "~1 GB per billion params"),
            ],
        )

    # -- model -------------------------------------------------------------
    entry["default_model"] = io.ask(
        "  Default model", default=str(entry.get("default_model") or "")
    )

    return entry


def _prompt_for_key(io: WizardIO, env_var: str) -> None:
    value = io.secret(f"  {env_var} (leave empty to skip)")
    if value.strip():
        write_env_var(env_var, value.strip())
        io.say(f"  Saved to .env as {env_var}.")
    else:
        io.say(f"  Skipped - the provider stays configured but unusable until "
               f"{env_var} is set.")


# -- role assignment --------------------------------------------------------


def _assign_roles(
    io: WizardIO, providers: dict[str, dict], existing_roles: dict[str, dict]
) -> dict[str, dict]:
    """Ask which provider drives each of the four agent roles (§3, §7)."""
    enabled = [name for name, entry in providers.items() if entry.get("enabled")]
    if not enabled:
        return existing_roles

    io.say("\n── Which model does what ────────────────────────────────────")
    io.say(
        "Each part of the agent can use a different provider. A cheap fast "
        "model routes well;\nthe presenter is the one the user actually reads.\n"
    )

    roles: dict[str, dict] = {}
    for role in AGENT_ROLES:
        previous = existing_roles.get(role, {}).get("provider")
        choices = [
            Choice(
                value=name,
                label=name,
                detail=str(providers[name].get("default_model", "")),
                recommended=(name == previous),
            )
            for name in enabled
        ]
        chosen = io.choose(
            f"{role} - {ROLE_DESCRIPTIONS[role]}",
            choices,
        )

        assignment: dict[str, str] = {"provider": chosen}

        # >> ONLY CARRY THE OLD MODEL OVERRIDE FORWARD IF THE PROVIDER DID NOT
        # >> CHANGE. A model name belongs to one provider. Re-running /config to
        # >> move `research` from openai to ollama and pressing Enter through the
        # >> prompts produced `{"provider": "ollama", "model": "gpt-4.1-mini"}` -
        # >> a config that looks deliberate, passes every validity check, and
        # >> fails at the first request with "model not found". Clearing it on a
        # >> provider change means Enter gives you the new provider's default,
        # >> which is what the user meant.
        previous_model = (
            str(existing_roles.get(role, {}).get("model", ""))
            if chosen == previous
            else ""
        )

        # An explicit per-role model override is optional; blank means "use the
        # provider's default_model", which keeps the config readable.
        override = io.ask(
            f"  model for {role} (blank = {providers[chosen].get('default_model', '?')})",
            default=previous_model,
        )
        if override.strip():
            assignment["model"] = override.strip()

        roles[role] = assignment

    return roles


# -- supporting config ------------------------------------------------------


def _ensure_mcp_config(io: WizardIO) -> None:
    """Create config/mcp_servers.json from the example on first run.

    Not interactive: the default (our own stdio server, everything else off) is
    correct for everyone, and asking six questions about MCP transports before
    the user has said a single word to the agent is a bad first impression.
    Enabling Tavily or the HTTP transport is a documented one-line edit.
    """
    if MCP_SERVERS_PATH.exists():
        return
    if not MCP_SERVERS_EXAMPLE_PATH.exists():
        return

    write_json(MCP_SERVERS_PATH, read_json(MCP_SERVERS_EXAMPLE_PATH))
    io.say(
        f"Created {MCP_SERVERS_PATH.name} from the example - the local tool "
        f"server is on; edit it to enable web search."
    )


def _provider_catalogue() -> dict[str, dict]:
    """The providers the wizard offers, read from the example config.

    >> DATA, NOT A HARD-CODED LIST (§14). Adding a provider means adding it to
    >> config/llm_providers.example.json and to PROVIDER_TYPES - the wizard
    >> picks it up with no change here. If the example file is missing, fall
    >> back to one bare entry per known type so setup still works on a repo
    >> someone has trimmed.
    """
    payload = read_json(LLM_PROVIDERS_EXAMPLE_PATH)
    providers = {
        name: entry
        for name, entry in (payload.get("providers") or {}).items()
        if not name.startswith("_")
    }
    if providers:
        return providers
    return {name: {"type": name, "enabled": False} for name in PROVIDER_TYPES}


def _provider_label(name: str, spec: ProviderSpec) -> str:
    hints = {
        "openai": "OpenAI API",
        "gemini": "Google Gemini API",
        "ollama": "local Ollama",
        "huggingface": "local Hugging Face (GPU)",
    }
    return f"{hints.get(name, name)} [{name}]"


def _mask(secret: str) -> str:
    """Show enough to recognise a key, never enough to use one."""
    if len(secret) <= 8:
        return "****"
    return f"{secret[:4]}…{secret[-4:]}"
