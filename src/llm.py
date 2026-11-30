"""
The only module that talks to the LLM provider (Groq). Everything else calls
complete_json(), so switching provider or model only changes this file.
"""

import copy
import json
import os
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "openai/gpt-oss-120b"

# gpt-oss reasons before answering; "low" keeps that short, which matters
# under the free tier's tokens-per-minute limit
DEFAULT_REASONING_EFFORT = "low"

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class LLMError(RuntimeError):
    pass


class RateLimited(LLMError):
    """
    A limit that waiting a few seconds won't fix (e.g. the daily token cap).
    """


def strict_schema(model_class):
    """
    JSON schema of a Pydantic model in the form strict structured outputs
    accept: nested models inlined (no $ref), titles dropped, every object with
    additionalProperties false and all of its properties required.
    """

    schema = model_class.model_json_schema()
    definitions = schema.pop("$defs", {})

    def resolve(node):

        if isinstance(node, list):
            return [resolve(item) for item in node]

        if not isinstance(node, dict):
            return node

        if "$ref" in node:
            return resolve(copy.deepcopy(definitions[node["$ref"].split("/")[-1]]))

        node = {key: resolve(value) for key, value in node.items() if key not in ("title", "default")}

        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))

        return node

    return resolve(schema)


class GroqLLM:

    def __init__(self, model=DEFAULT_MODEL, reasoning_effort=DEFAULT_REASONING_EFFORT, max_retries=5):

        # Imported here so the rest of the app (and the tests) work without the SDK
        from groq import Groq

        load_dotenv(ENV_PATH)

        if not os.environ.get("GROQ_API_KEY"):
            raise LLMError(f"GROQ_API_KEY is not set; add it to {ENV_PATH}")

        self.model = model
        self.reasoning_effort = reasoning_effort

        # The SDK retries 429 (rate limit) and 5xx itself, waiting for retry-after
        self.client = Groq(max_retries=max_retries)

        # Running totals, for cost and rate-limit planning
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete_json(self, messages, model_class, name):
        """
        Sends the messages and returns the reply as a dict that matches
        model_class's schema (enforced by the API's strict mode).
        """

        from groq import RateLimitError

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                reasoning_effort=self.reasoning_effort,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": strict_schema(model_class)},
                },
            )
        except RateLimitError as error:
            # Still limited after the SDK's retries: usually the daily cap
            raise RateLimited(str(error)) from error

        self.usage["requests"] += 1
        self.usage["prompt_tokens"] += response.usage.prompt_tokens
        self.usage["completion_tokens"] += response.usage.completion_tokens

        content = response.choices[0].message.content

        try:
            return json.loads(content)
        except (TypeError, json.JSONDecodeError) as error:
            raise LLMError(f"model returned invalid JSON: {content!r:.200}") from error
