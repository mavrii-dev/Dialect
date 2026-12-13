# DIALECT

**Ideas deserve a challenge.**

DIALECT is a terminal-first AI debate partner. It takes a topic and your position, then argues the other side using a LangGraph pipeline: it analyzes your argument, builds counterarguments, stress-tests both sides, writes a reply, scores the reasoning, and can produce a structured final report.

No web app, no accounts, no frontend. Just a CLI, SQLite, and Groq.

## Features

- **Adversarial but honest debate** — DIALECT challenges reasoning instead of manufacturing fake agreement.
- **Five debate modes** — adversarial, Socratic, steelman, devil's advocate, and free-form.
- **Structured argument analysis** — claims, premises, evidence quality, hidden assumptions, fallacies, steelman, and unanswered objections.
- **Self-critique before replying** — a critic reviews DIALECT's plan, and one bounded revision is allowed per turn.
- **Reasoning-quality scoring** — logical consistency, evidence, relevance, argument strength, objection handling, and intellectual honesty.
- **Concessions and position changes** — genuine concessions are tracked and deduplicated; position changes are recorded.
- **Resumable debates** — metadata lives in SQLite and graph state is checkpointed separately.
- **Final reports** — `/conclude` produces a structured verdict, strongest/weakest arguments, and score summary, with a deterministic fallback if the judge model fails.
- **No-network test suite** — 42 tests use a fake LLM client; no API calls or keys required.

## Requirements

- Python **3.12+**
- A [Groq API key](https://console.groq.com/keys)
- `ffmpeg` is **not** required — DIALECT is text-only.

## Quick start

```bash
git clone https://github.com/mavrii-dev/Dialect.git
cd Dialect

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Add your key to `.env`:

```dotenv
GROQ_API_KEY=gsk_your_key_here
```

Then launch:

```bash
python main.py
```

You can also set or change the API key from the in-app **Settings** menu; it is written to the local `.env`.

Show the version:

```bash
python main.py --version
```

## Usage

Start a debate from the main menu, enter a topic and your position, then type arguments at the `You ›` prompt. Text that does not begin with `/` is sent to DIALECT.

### Commands

| Command | Action |
| --- | --- |
| `/help` | Show available commands. |
| `/conclude` | Generate the final report and end the debate. |
| `/score` | Show the latest and average reasoning scores. |
| `/position` | Show both sides' current positions. |
| `/history` | Show previous rounds. |
| `/mode` | Change the debate mode. |
| `/save` | Force-save the current debate. |
| `/clear` | Clear the terminal and redraw the header. |
| `/exit`, `/quit` | Save and leave. |

### Modes

| Mode | Style |
| --- | --- |
| Adversarial | Actively challenges your position and presses weak points. |
| Socratic | Exposes assumptions through focused questions. |
| Steelman | Reconstructs your strongest case first, then challenges it. |
| Devil's Advocate | Defends the opposing view without asserting falsehoods as facts. |
| Free Debate | Natural, unstructured intellectual conversation. |

## Configuration

Configuration is read from environment variables and a project-local `.env`. Existing environment variables are not overwritten by `.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Required for real debates. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Default Groq chat model. |
| `GROQ_TEMPERATURE` | `0.7` | Default sampling temperature. |
| `GROQ_DEBATER_MODEL` | — | Optional per-agent model override. |
| `GROQ_CRITIC_MODEL` | — | Optional per-agent model override. |
| `GROQ_JUDGE_MODEL` | — | Optional per-agent model override. |
| `GROQ_DEBATER_TEMPERATURE` | — | Optional per-agent temperature. |
| `GROQ_CRITIC_TEMPERATURE` | — | Optional per-agent temperature. |
| `GROQ_JUDGE_TEMPERATURE` | — | Optional per-agent temperature. |
| `GROQ_REQUEST_TIMEOUT` | `60` | Per-request timeout in seconds. |
| `DIALECT_MAX_RETRIES` | `4` | Retries for transient provider errors. |
| `DIALECT_STREAMING` | `true` | Stream response tokens to the CLI. |
| `DIALECT_DATA_DIR` | `~/.local/share/dialect` | Data directory. |
| `DIALECT_DB_PATH` | `<data_dir>/dialect.db` | Metadata/messages/scores database. |
| `DIALECT_CHECKPOINT_DB` | `<data_dir>/checkpoints.db` | LangGraph checkpoint database. |
| `DIALECT_LOG_PATH` | `<data_dir>/dialect.log` | Log file. |
| `DIALECT_SUMMARY_TRIGGER_MESSAGES` | `40` | Approximate message count before summarization. |
| `DIALECT_SUMMARY_KEEP_LAST` | `10` | Recent messages kept verbatim after summarization. |
| `DIALECT_MAX_CONTEXT_TURNS` | `8` | Recent rounds included in prompts. |
| `DIALECT_LOG_LEVEL` | `INFO` | Logging level. |

## How it works

```text
START
  → topic_analyzer
  → argument_analyzer
  → summarize?             (when the transcript grows)
  → opponent
  → critic
  → opponent_revision?     (at most once per turn)
  → response_generator
  → judge
  → END
```

Key design choices:

- The topic is framed and DIALECT's opening position is generated when the debate is created.
- Each turn streams through LangGraph; token updates come only from the `response_generator` node.
- The critic can trigger a single revision, preventing unbounded critique loops.
- Judge failures do not destroy the turn: the reply is saved with a null evaluation, and reports fall back to deterministic scoring.
- Scoring measures reasoning quality, not whether the judge agrees with the conclusion.

### Project layout

```text
main.py                 Typer entry point
config.py               Environment/settings and paths
agents/                 Topic, argument, opponent, critic, judge, summarizer, response
graph/                  LangGraph state, nodes, routing, workflow, prompt context
core/                   Engine, LLM client, scoring, exceptions, logging
schemas/                Pydantic request/state/result models
persistence/            SQLite metadata repository and checkpoint saver
prompts/                Debate prompts and mode instructions
cli/                    Rich renderer, commands, menus, interactive loop
tests/                  Offline unit/integration tests
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers graph routing, agents and schemas, command parsing, invalid input, persistence/resume, scoring, fallbacks, concessions, position changes, and renderer output. All model calls are mocked.

## Data and privacy

- Debates, messages, scores, concessions, and reports are stored locally in SQLite.
- LangGraph checkpoints live in a separate local SQLite file.
- Logs are written locally.
- The only external service is Groq, which receives the prompts needed to generate debate turns.
- `.env` and local databases are gitignored.

## Limitations

- Text-only; there is no audio or voice interface.
- Requires network access and a valid Groq key for real debates.
- Scores are model judgments about reasoning quality, not objective truth.
- Very long debates rely on summaries, so some early nuance may be condensed.
