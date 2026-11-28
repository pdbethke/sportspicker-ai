# SPDX-License-Identifier: Elastic-2.0
"""
An agent, built from its spec: instructions, a model, and the tools its job
allows (Sigma's building blocks: data, tools, instructions, outputs). The
model is required: which seat a run uses is decided at admission, never here.
"""
from .ports import AgentSpec, Port
from .tools import port_tools


def build_agent(spec: AgentSpec, port: Port, *, model, extra_tools: list):
    from strands import Agent

    return Agent(model=model, system_prompt=spec.instructions,
                 tools=[*port_tools(spec, port), *extra_tools],
                 name=spec.name, callback_handler=None)
