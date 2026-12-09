# sportspicker-ai

The AI half of SportsPicker: seats, sampled decisions, agents and their
tools, run on [Strands Agents](https://strandsagents.com) and Claude, through
Anthropic's API or Amazon Bedrock (each seat names its provider).

It holds no database and imports none (`tests/test_boundary.py` fails if it
does). It is what runs where the internet is: it talks to the model's provider and to the
outside sources a club approves, and everything it needs from SportsPicker,
or leaves behind, crosses a **port** (`sportspicker_ai/ports.py`): admit a
run, call a SportsPicker tool, record what was spent and decided. The
SportsPicker API implements the port; on AWS each call is a Lambda invoke
into the private network that holds the database, on a laptop a call in the
same process.

## What is in it

| Module | What it does |
|---|---|
| `seats.py` | A seat: the one place a run becomes a model. Provider (`anthropic` or `bedrock`), model id, how many times a decision is asked (`samples`), a token ceiling per run. No defaults. |
| `prices.py` | What each model costs, by provider, dated. A seat may only name a priced model. |
| `decide.py` | A closed choice asked `samples` times; the answer is the most common, the confidence the share that agreed. |
| `usage.py` | Tokens and cost per call. An unknown price is `None`, never 0. |
| `refusals.py` | A failure in our own words: the refusals a first install meets get a fixed sentence; anything else stays its class name. A provider's message is never kept. |
| `access.py` | What an account needs before it can run an agent, checked from the terminal. Anthropic's API: the key (a free model listing) and which models it can call. Bedrock: credentials, Anthropic's use case form (sent from the terminal), which models the account can call, and whether AWS holds a model's quotas at 0 (only AWS Support lifts that). Each model is proven by one tiny streamed call. |
| `setup.py` | From a fresh install to a proven seat in one re-runnable flow: the provider, its credentials, (Bedrock) the use case form, a seat from the models that work, its proof, the club's budget. Asks for every answer; the database is behind a small `Sink`. |
| `hosts.py` | Which outside sources a run may reach: https, an approved host, public addresses only. |
| `tools.py` | SportsPicker's tools as the model sees them. Write tools are never given to the model; the job runner calls them. |
| `jobs.py` | The four jobs: play a round, suggest a pick, write a recap, chat. |

Parts are ported from earlier work by the same authors.

## Running the tests

No AWS account is needed: the tests use a scripted model.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

## Using it

`sportspicker-api` pins this repository by commit. To run an agent for real
you need either Anthropic's API (an organization at console.anthropic.com,
with prepaid credit) or an AWS account whose Bedrock can call the seat's
model; see the API's README. A new AWS account can have every Bedrock quota
held at 0 until AWS Support lifts it, so Anthropic's API is the quicker start.

An Anthropic seat is handed a ready-made `anthropic.AsyncAnthropic` client
(`seats.model_factory(anthropic_client=...)`), and setup a sync
`anthropic.Anthropic` (`setup.AnthropicClients`). How that client signs in,
an API key or a federated workload identity, is the caller's choice; nothing
here reads a key.

## Licence

[Elastic License 2.0](LICENSE).
