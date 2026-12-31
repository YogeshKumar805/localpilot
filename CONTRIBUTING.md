# Contributing to LocalPilot

Thanks for your interest in improving LocalPilot.

## Before you start

- Search the existing issues first.
- For larger changes, open an issue to discuss the approach before writing code.
- Report vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.
- The project does not have a license yet. If that affects your contribution, raise it in an issue first.

## Development setup

Follow the [installation steps](README.md#installation), then run the tests:

```bash
pytest tests/ -v
```

The tests do not need Ollama or network access.

## Adding a tool

1. Create a function in `tools/` that accepts an arguments dictionary and returns a `ToolResult`.
2. Validate the arguments, and return `ok=False` with a clear message for expected failures.
3. Add a `ToolSpec` entry to `TOOL_REGISTRY` in `tools/__init__.py`.
4. Add the tool name to `VALID_TOOLS` in `agent/schemas.py`. Without this, the parser rejects calls to it.
5. Add tests and update the tools table in the README.

Label any external content as untrusted in the observation returned to the model.

## Pull requests

- Keep each pull request focused on one change.
- Add or update tests when behavior changes.
- Update the README, `.env.example` and changelog when relevant.
- Never commit `.env` files, credentials, logs or private data.
- Explain what changed, why, and how you tested it.

## Bug reports

Include your operating system, Python version, Ollama version, model name, steps to reproduce, and the expected and actual results. Remove private information from logs and prompts.
