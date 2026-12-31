# Security Policy

## Supported versions

Security fixes are applied to the latest code on the `main` branch.

## Reporting a vulnerability

Please do not post exploit details in a public issue. If the repository's **Security** tab offers **Report a vulnerability**, use it. Otherwise, open an issue asking for a private contact channel, without including sensitive details.

Useful details to share privately include the affected file, steps to reproduce, the impact, and any suggested fix.

## Existing safeguards

- The model has no shell or code execution tool.
- The calculator uses a restricted syntax tree evaluator instead of `eval()`.
- Webpage downloads have a timeout and a 3 MB limit.
- Agent runs have a hard step limit.
- Model actions are validated before a tool runs.

## Known risks

- **Prompt injection:** Webpages and uploaded files may contain hostile instructions. Prompt labels reduce this risk but cannot prevent it.
- **Internal network access:** `read_webpage` does not block private or loopback addresses. The search-result URL check applies only after a search has returned results, and redirects are followed.
- **Data in search queries:** The model may include details from a task or attached file in a query sent to DuckDuckGo.
- **Resource use:** The calculator limits expression size but not exponent size, so a very large power could use excessive CPU or memory.
- **Shared use:** The app has no authentication, and uploaded files are held in process-wide state. Simultaneous users could affect or access each other's files.

Run LocalPilot for a single trusted user on a trusted machine. Do not expose the app or Ollama to the public internet.
