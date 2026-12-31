# 🧭 LocalPilot

**A local, multi-step research and decision agent, powered by [Ollama](https://ollama.com).**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama-000000?logo=ollama&logoColor=white)
![No API key](https://img.shields.io/badge/API%20key-not%20required-2ea44f)

LocalPilot takes a complex question, plans an approach, chooses its own tools, and builds an answer you can trace step by step. The language model runs on your machine, so there is no API key and no per-token cost.

## Contents

- [Overview](#overview)
- [Key features](#key-features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the app](#running-the-app)
- [Usage examples](#usage-examples)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Security and privacy](#security-and-privacy)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Overview

Many useful questions need several operations: research, calculation, comparison, then a recommendation. A single chatbot reply cannot look up current facts, is unreliable at arithmetic, and does not show how it reached its conclusion.

LocalPilot handles these questions as an agent. On each turn the model picks one action, the app runs it, and the result informs the next decision. The Streamlit interface shows the plan, every tool call and the sources alongside the final answer.

## Key features

- **Iterative agent loop.** The model plans, acts, observes and repeats until it can answer. The tool order is not hardcoded.
- **Four tools.** Web search, webpage reader, safe calculator, and a reader for uploaded TXT, MD and CSV files.
- **Local inference.** All model calls go to your configured Ollama server.
- **Validated output.** Each model decision is parsed as JSON and checked with Pydantic, with one repair retry.
- **Bounded runs.** The step limit defaults to 10 and is capped at 15. At the limit, the agent makes one last attempt to answer from what it has gathered.
- **Sources tracked in code.** The Sources list comes from URLs returned by the tools, not from model text.
- **Small-model guardrails.** After a search returns results, page reads are limited to those URLs. Exact duplicate tool calls reuse the earlier result.
- **Markdown export.** Download the answer, activity trail and sources as one report.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI["Streamlit UI<br/>app.py"]
    UI --> AC["Agent loop<br/>agent/agent.py"]
    AC -->|objective| PL["Planner<br/>agent/planner.py"]
    PL -->|plan| AC
    AC <-->|"messages / JSON action"| LLM["Ollama client<br/>llm/ollama_client.py"]
    PL <--> LLM
    LLM <--> OS[("Local Ollama server")]
    AC -->|tool_call| TR["Tool registry<br/>tools/__init__.py"]
    TR --> WS["web_search"]
    TR --> WP["read_webpage"]
    TR --> CA["calculator"]
    TR --> FR["read_local_file"]
    WS & WP & CA & FR --> OB["Observation + sources"]
    OB --> AC
    AC -->|outcome| SY["Report formatting<br/>agent/synthesis.py"]
    SY --> UI
```

1. The planner makes one model call to turn the task into three to six short steps.
2. On each turn, the model returns either a `tool_call` or a `final` action as JSON.
3. The app validates the action, runs the tool, and adds a compact observation to the conversation.
4. The loop ends when the model returns `final`, the step limit is reached, or a model call fails.

### Tools

| Tool | Purpose | Safeguards |
|---|---|---|
| `web_search` | Searches DuckDuckGo through `ddgs`, with an HTML fallback | At most 10 results per query |
| `read_webpage` | Fetches a page and extracts its readable text | HTTP(S) and HTML only, 3 MB download cap, truncated text |
| `calculator` | Arithmetic, percentages, averages and weighted scores | Restricted AST evaluator, no `eval()` |
| `read_local_file` | Reads a file attached in the UI | `.txt`, `.md` and `.csv` only, truncated text |

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| Interface | Streamlit |
| Local model runtime | Ollama HTTP API, `qwen2.5:3b` by default |
| Validation | Pydantic 2 |
| Search and extraction | ddgs, Requests, Beautiful Soup, lxml |
| Configuration | python-dotenv |
| Tests | pytest |

## Project structure

```text
localpilot/
├── app.py                       # Streamlit interface
├── config.py                    # Environment-based settings
├── agent/
│   ├── agent.py                 # Iterative agent loop
│   ├── planner.py               # Initial plan generation
│   ├── schemas.py               # Action, result and outcome models
│   └── synthesis.py             # Report and source formatting
├── llm/
│   └── ollama_client.py         # Ollama HTTP client
├── tools/
│   ├── __init__.py              # Tool registry and dispatch
│   ├── web_search.py
│   ├── webpage_reader.py
│   ├── calculator.py
│   └── file_reader.py
├── tests/
│   ├── test_agent_components.py
│   └── test_calculator.py
├── .env.example
├── requirements.txt
├── CHANGELOG.md
├── CONTRIBUTING.md
└── SECURITY.md
```

## Installation

You need Python 3.10 or newer, [Ollama](https://ollama.com), and about 1.9 GB of disk space for the default model.

**1. Clone the repository**

```bash
git clone https://github.com/YogeshKumar805/localpilot.git
cd localpilot
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the model**

```bash
ollama pull qwen2.5:3b
```

## Configuration

The defaults work without any configuration. To change them, copy the example file and edit the copy:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model used for planning, decisions and answers |
| `OLLAMA_TIMEOUT` | `120` | Seconds to wait for each model response |
| `MAX_AGENT_STEPS` | `10` | Maximum agent steps per run, capped at 15 |
| `SEARCH_RESULTS_LIMIT` | `5` | Default number of results per search |
| `REQUEST_TIMEOUT` | `10` | Timeout in seconds for page fetches and the fallback search |
| `MAX_PAGE_CHARS` | `3000` | Characters kept from each webpage or uploaded file |

No secrets are required. Restart the app after changing `.env`.

## Running the app

Make sure Ollama is running. If it did not start automatically, run `ollama serve` in another terminal. Then start the app:

```bash
streamlit run app.py
```

Open the local URL that Streamlit prints, usually `http://localhost:8501`.

## Usage examples

Enter a task or select one of the built-in examples, then choose **Run Agent**.

| Goal | Example task |
|---|---|
| Quick calculation | What's 15% of 84,500? |
| Product research | I have a budget of ₹80,000 and want a laptop for programming and running local AI models. Research suitable options, compare them, calculate a weighted score, and recommend the best one. |
| Technology comparison | Compare three popular Python approaches for building an AI agent, research their strengths and weaknesses, and recommend the best approach for a prototype. |
| Budget planning | I have a ₹1,00,000 budget for a workstation. Allocate 55% to the computer, 20% to monitor/peripherals, 15% to software/cloud, and keep the rest as contingency. |

To ask about a document, attach a TXT, MD or CSV file and mention its filename in the task.

You can also run the agent from Python, from the project root:

```python
from agent.agent import Agent

for event in Agent().run("What's 15% of 84,500?"):
    if event.type == "final":
        print(event.data["outcome"].final_answer)
    elif event.type == "error":
        print(event.data["message"])
```

## Testing

```bash
pytest tests/ -v
```

The 25 unit tests cover the calculator, action parsing, and tool registry. They do not need Ollama or network access. The full agent loop, live web search and the interface have no automated tests yet.

## Troubleshooting

| Problem | What to try |
|---|---|
| "Cannot reach Ollama" | Run `ollama serve` and check `OLLAMA_BASE_URL`. |
| "Model not found" | Run `ollama pull qwen2.5:3b`, or set `OLLAMA_MODEL` to a model shown by `ollama list`. |
| The status is connected, but runs say the model is unavailable | The status check accepts any tag of the same model family. Pull the exact tag set in `OLLAMA_MODEL`. |
| Runs are slow or time out | Raise `OLLAMA_TIMEOUT`, or try a smaller model such as `qwen2.5:1.5b`. CPU-only inference can take a minute or more even for simple tasks. |
| Web search returns no results | DuckDuckGo may be limiting automated requests. Wait and retry, or upgrade the client with `pip install -U ddgs`. |
| A webpage has little or no text | The page may need JavaScript, which the reader does not run. |
| Port 8501 is in use | Run `streamlit run app.py --server.port 8502`. |

## Security and privacy

- With the default `OLLAMA_BASE_URL`, prompts and uploaded files are sent only to the Ollama server on your machine.
- Search queries go to DuckDuckGo, and page requests go to the websites being read. The model writes the queries, so **they can include details from your task or attached files**.
- Uploaded files and run history are kept in memory and are not written to disk by LocalPilot.
- The model has no shell or code execution tool.
- Webpage and file content is labelled as untrusted in the prompt. This reduces prompt injection risk but does not remove it.
- The app has no authentication and is designed for one local user. Do not expose it to the internet.

To keep Streamlit on your own machine only, run:

```bash
streamlit run app.py --server.address localhost
```

See [SECURITY.md](SECURITY.md) for known risks and how to report a vulnerability.

## Limitations

- Small local models can make reasoning mistakes. Verify important answers against the listed sources.
- A listed source may have appeared in search results without being opened by the agent.
- Web search relies on an unofficial DuckDuckGo client and can be rate-limited or return nothing.
- Tools run one at a time, and each run starts without memory of earlier runs.
- PDF, DOCX and XLSX files are not supported.

## Roadmap

These are ideas, not existing features:

- [ ] Run independent tool calls in parallel
- [ ] Support PDF, DOCX and XLSX files
- [ ] Save sessions across restarts
- [ ] Add retrieval or vector memory
- [ ] Check claims against several sources
- [ ] Review the draft answer against the evidence before returning it
- [ ] Ask for approval before sensitive tool calls
- [ ] Add browser automation for JavaScript-heavy pages

## Contributing

Bug reports and focused improvements are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) to get started, and see [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

No license has been chosen for this project yet, so default copyright rules apply. Please contact the repository owner before reusing or redistributing the code. Third-party dependencies remain under their own licenses.
