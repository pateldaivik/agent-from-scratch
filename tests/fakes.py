"""A scripted stand-in for the OpenAI client, shared by the agent tests."""

import json
from types import SimpleNamespace as NS

import httpx
import openai


def call(name, args, call_id="c1"):
    """A tool call. args is a dict, or a raw string to fake what the model literally sent."""
    raw = args if isinstance(args, str) else json.dumps(args)
    return NS(type="function_call", name=name, arguments=raw, call_id=call_id)


def answer(text):
    return NS(output=[NS(type="message")], output_text=text)


def turn(*calls):
    """One model turn that asks for these tool calls."""
    return NS(output=list(calls))


class FakeClient:
    """Plays back scripted model responses and records what it was sent."""

    def __init__(self, script):
        self.script, self.sent = list(script), []
        self.responses = self

    def create(self, **kwargs):
        self.sent.append(kwargs)
        step = self.script.pop(0)
        if isinstance(step, Exception):  # script an API failure, e.g. a 429
            raise step
        return step


def rate_limited():
    """The exception the OpenAI SDK raises on HTTP 429."""
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return openai.RateLimitError(
        "rate limited", response=httpx.Response(429, request=req), body=None
    )
