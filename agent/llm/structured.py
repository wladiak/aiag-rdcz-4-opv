"""Getting a typed object out of a model, reliably (CLAUDE.md §3).

The supervisor needs a *plan object*, not prose. LangChain offers
`model.with_structured_output(Schema)` for exactly this, and it is the right
first choice against a frontier API. This module exists because it is not
reliable enough against everything §7 lets you configure - and this project
explicitly supports pointing the supervisor at a local llama3.1:8b.

>> WHAT ACTUALLY GOES WRONG, AND WHY THERE ARE TWO CHANNELS BELOW.
>> `with_structured_output` defaults to grammar-constrained JSON decoding.
>> On small local builds that is fragile specifically for FREE-TEXT fields -
>> enum-only schemas come out clean, and then a schema with a `description:
>> str` collapses mid-string into a repetition loop until max_tokens. The
>> tool-calling path avoids that, but some servers reject the OBJECT-valued
>> `tool_choice` LangChain sends to force a specific tool, accepting only the
>> strings "none"/"auto"/"required".
>>
>> So: bind the schema as the ONLY tool and force it with the STRING
>> "required". With one tool bound, "required" and "call this tool" are the
>> same instruction, and every server understands it.
>>
>> AND THEN THE MODEL SOMETIMES ANSWERS IN THE MESSAGE BODY ANYWAY.
>> `tool_choice="required"` is a request, not a guarantee; a model handed a
>> task that looks like "produce JSON" will sometimes produce JSON in a
>> ```fence with finish_reason="stop" and no tool call at all - perfectly
>> correct data, sitting there unparsed. Rejecting that means failing on output
>> that is completely usable, so channel 2 reads the content and validates it
>> against the same schema.
>>
>> The general rule worth taking away: be STRICT about the shape you accept and
>> LIBERAL about the channel it arrives on. Pydantic validation is what keeps
>> that liberal channel safe rather than sloppy.

>> AND CHANNEL 3: SOME MODELS CANNOT CALL TOOLS AT ALL.
>> The local Hugging Face provider (agent/llm/huggingface_local.py) raises
>> NotImplementedError from bind_tools, because tool calling over raw
>> transformers means parsing each model family's invented syntax.
>>
>> That made the SUPERVISOR unusable on it - which was a genuine design bug,
>> because the module's own docstring recommends huggingface for exactly that
>> role. The supervisor never calls an MCP tool; it only needs a Plan object.
>> Requiring the tool-calling CHANNEL to deliver structured output quietly
>> imposed a tool-calling REQUIREMENT on a node that has no tools:
>>
>>     NotImplementedError: The local Hugging Face provider does not implement
>>     tool calling ... use huggingface for 'supervisor' or 'presenter'.
>>
>> - raised while following that very advice.
>>
>> So when bind_tools is unavailable we ask for JSON in the prompt and validate
>> the reply against the same schema. Less reliable on small models, and that
>> is the honest trade: it is the difference between a degraded planner and no
>> planner at all.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model did not return a usable object for the requested schema.

    Raised rather than returning None: a None travels to wherever it is used
    and dies there as `'NoneType' object has no attribute 'steps'`, several
    frames away from the actual problem.
    """


_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _json_from_text(text: str) -> dict[str, Any] | None:
    """Find a JSON object in a model's prose reply."""
    candidates: list[str] = []

    fenced = _FENCED_JSON.search(text)
    if fenced:
        candidates.append(fenced.group(1))

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


async def structured_call(
    model: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage] | str,
) -> T:
    """Ask `model` for one `schema` object. Async, because the graph is."""
    if isinstance(messages, str):
        from langchain_core.messages import HumanMessage

        messages = [HumanMessage(content=messages)]

    try:
        bound = model.bind_tools([schema], tool_choice="required")
    except NotImplementedError:
        # Channel 3: the model has no tool-calling API. Ask in the prompt.
        return await _json_prompt_call(model, schema, messages)

    parser = PydanticToolsParser(tools=[schema], first_tool_only=True)

    message = await bound.ainvoke(messages)

    # Channel 1: a real tool call. What we asked for.
    parsed = parser.invoke(message)
    if parsed is not None:
        return parsed  # type: ignore[return-value]

    # Channel 2: JSON in the message body. What we sometimes get anyway.
    payload = _json_from_text(str(message.content or ""))
    if payload is not None:
        try:
            return schema.model_validate(payload)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"The model returned JSON that is not a valid "
                f"{schema.__name__}: {exc}"
            ) from exc

    finish = getattr(message, "response_metadata", {}).get("finish_reason")
    hint = ""
    if finish == "length":
        # Naming this is the difference between "raise max_tokens" and "fix
        # your schema", and you cannot tell which from a NoneType error.
        hint = (
            " The model ran out of output tokens mid-call - the schema may be "
            "too large, or max_tokens too small."
        )
    raise StructuredOutputError(
        f"No {schema.__name__} was returned (finish_reason={finish!r}).{hint}"
    )


async def _json_prompt_call(
    model: BaseChatModel, schema: type[T], messages: list[BaseMessage]
) -> T:
    """Structured output for models with no tool-calling API.

    Appends the JSON schema and an instruction to the conversation, then
    validates whatever comes back.

    >> THE SCHEMA IS SENT AS ACTUAL JSON SCHEMA, not as an English description
    >> of the fields. Models are far better at filling in a shape they can see
    >> than at inferring one from prose, and it costs a few dozen tokens. The
    >> field descriptions written on the Pydantic model travel with it, so the
    >> guidance already written for the tool-calling path is reused verbatim
    >> rather than duplicated in a second prompt that would drift.
    """
    from langchain_core.messages import HumanMessage

    instruction = (
        "Reply with ONE JSON object and nothing else - no explanation, no "
        "markdown fence, no preamble. It must match this JSON schema:\n\n"
        f"{json.dumps(schema.model_json_schema(), indent=2)}"
    )

    reply = await model.ainvoke([*messages, HumanMessage(content=instruction)])
    text = str(reply.content or "")

    payload = _json_from_text(text)
    if payload is None:
        raise StructuredOutputError(
            f"The model does not support tool calling, and its reply contained "
            f"no JSON object for {schema.__name__}. Got: {text[:200]!r}"
        )

    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"The model returned JSON that is not a valid {schema.__name__}: {exc}"
        ) from exc
