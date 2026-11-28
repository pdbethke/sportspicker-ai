# SPDX-License-Identifier: Elastic-2.0
"""A scripted Strands model: no network, no AWS. Each structured-output call
takes the next scripted answer; each answer reports the scripted usage."""
from collections.abc import Iterable
from typing import Any

from strands.models.model import Model

USAGE = {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110,
         "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0}


class StubModel(Model):
    def __init__(self, *, answers: Iterable[Any] = (), replies: Iterable[Any] = (),
                 model_id: str = "global.anthropic.claude-haiku-5-5"):
        self.answers = list(answers)   # for structured_output: a dict, or an Exception to raise
        self.replies = list(replies)   # for stream: see stream()
        self.config = {"model_id": model_id}
        self.prompts: list = []
        #: The tool names offered on each streamed turn.
        self.offered: list[list[str]] = []

    def update_config(self, **config):
        self.config.update(config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        yield {"stop": ("tool_use", {"role": "assistant", "content": []}, dict(USAGE), {})}
        yield {"output": output_model(**answer)}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        """Each reply is ("text", str) or ("tool", name, input) or an Exception."""
        self.prompts.append(messages)
        self.offered.append([t["name"] for t in (tool_specs or [])])
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        yield {"messageStart": {"role": "assistant"}}
        if reply[0] == "text":
            yield {"contentBlockDelta": {"delta": {"text": reply[1]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        else:
            _, name, tool_input = reply
            import json
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": f"t{len(self.prompts)}"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        yield {"metadata": {"usage": dict(USAGE), "metrics": {"latencyMs": 1}}}
