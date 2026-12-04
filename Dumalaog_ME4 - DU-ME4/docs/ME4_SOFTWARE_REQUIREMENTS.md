# ME4 software requirements and verification plan

Status: implementation baseline and acceptance plan, 2026-12-02 (Asia/Manila)

## 1. Purpose and source scope

ME4 is a full-duplex voice-and-text agent with retrieval, web search, safe
actions, multi-agent execution, and a browser workspace. The requirements are
derived from the local AI 222 Agents lesson,
`AI 222/Deep-Learning-Experiments/lecture_notes/2026/20_agents.pdf`, especially:

- pages 2–4: agent abilities, fixed-memory limitation, tools, and roadmap;
- pages 10–12: perception, text/audio, and tool-enhanced perception;
- pages 13–16: ReAct-style reasoning, planning, reflection, and specialist
  multi-agent systems;
- pages 17–21: short- and long-term memory, RAG, vector/database/text storage,
  experience and knowledge storage, and bounded context;
- pages 22–25: actions, orchestration, outcomes, and MCP Resources, Tools, and
  Prompts;
- pages 27–29: MCP server/client and local/web transports;
- pages 32–34: a foundation model orchestrating small models, tools, memory,
  sensors, and actuators, with portable, modular, scalable, distributed, and
  easy-to-deploy design principles.

The acceptance boundary is explicit. Offline tests prove deterministic code and
safe contracts. Provider tests require network access and configured runtime
credentials. Physical audio and actuator claims require a separate device test;
they are never inferred from a unit test or a healthy HTTP endpoint.

## 2. Functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| FR-01 | Accept text prompts and return readable Markdown, code blocks, lists, citations, and safe external links without HTML injection. | `test_requirements.py::test_fr01_text_markdown_and_safe_links`; `test_ui.py` |
| FR-02 | Provide a full-duplex voice path: microphone/VAD/ASR input, TTS output, device selection, and microphone barge-in that interrupts playback. | `test_pipeline.py`; `test_requirements.py::test_fr02_full_duplex_surface`; browser/device acceptance remains an external gate. |
| FR-03 | Provide bounded public web search with query validation, source URLs, snippets, retrieval timestamps, and short-term result caching. | `test_web_search.py`; task-manager web route test. Live provider health is separate. |
| FR-04 | Provide RAG over workspace evidence with bounded chunks, citations/line ranges, sensitive-file exclusion, long-term memory storage, and memory retrieval in RAG prompts. | `test_rag.py`; `test_memory.py`; task-manager RAG tests. |
| FR-05 | Implement observable ReAct-like action orchestration: plan/queue, retrieve or invoke a tool, record progress, process outcomes, and report errors without inventing results. | `test_tasks.py`; `test_mcp.py`; task event snapshots. |
| FR-06 | Perform bounded reflection/self-check after outcomes and expose findings without exposing hidden chain-of-thought; retain errors for repair. | `test_reflection.py`; task `reflection` snapshots. |
| FR-07 | Run independent prompts concurrently and support specialist roles for planning, research, action, memory, reflection, and error handling, with partial-failure reporting. | `test_multi_agent.py`; task-manager concurrency test. |
| FR-08 | Generate a credential-safe GitHub Pages plan and perform an explicit, confirmed publish only with a protected `GITHUB_TOKEN`; never print or persist token values. | `test_github_pages.py`; live publish is opt-in and requires a named repository plus user confirmation. |
| FR-09 | Expose discoverable MCP-style Resources, Tools, and Prompts, with JSON-RPC methods for initialize, list, read/get, and tool call. | `test_mcp.py`; `/api/mcp` endpoint. |
| FR-10 | Keep model, ASR, TTS, VAD, retrieval, memory, and action providers replaceable through configuration and Python protocols/classes. | `test_config.py`, adapter tests, and import/compile checks. |
| FR-11 | Support agent work actions needed for software development: bounded workspace inspection, code generation/editing, and test execution through the underlying Codex workspace tools. | Codex bridge sandbox tests plus a live provider smoke test when the Qwen/Codex runtime is reachable. |
| FR-12 | Provide extension points for SQL/database perception, sensor inputs, and actuators without claiming physical hardware that is not connected. | MCP registry and device selectors are tested locally; physical/third-party adapters remain explicit deployment gates. |

## 3. Non-functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| NFR-01 | No credential values, secret files, VPN bodies, or protected deployment folders enter source, logs, prompts, or returned UI payloads. | Secret-name exclusion tests, token-gated publisher tests, and repository scan. |
| NFR-02 | Keep UI/API responses bounded, safe, and source-linked; provider failure becomes a user-readable status rather than a traceback or secret leak. | Web handler tests and safe error assertions. |
| NFR-03 | Preserve foreground responsiveness while long retrieval/team work runs in a bounded executor. | `test_tasks.py` concurrency checks. |
| NFR-04 | Make evidence reproducible: records contain task IDs, stages, timestamps, elapsed time, sources, and reflection findings. | Task snapshot tests. |
| NFR-05 | Run from the shared workspace `.venv`; do not create a repository-local or course-local environment. | Setup/handoff policy and command evidence. |
| NFR-06 | Keep external side effects explicit and reversible where possible. GitHub publishing defaults to a dry-run plan and needs confirmation. | GitHub publisher tests. |
| NFR-07 | Keep the deployment portable from workstation to Pi/server by using configurable HTTP-compatible providers and a systemd/launcher seam. | Configuration and launcher smoke checks; Pi audio remains a device gate. |

## 4. Operational acceptance gates

The local release is acceptable only when the complete ME4 Python suite passes,
the requirements traceability test passes, and the web server exposes health,
tasks, voice, MCP, and static UI routes. The following are deliberately
separate gates and must not be reported as passed from local unit tests:

1. authenticated Qwen text, ASR, and TTS provider turn;
2. a human spoken turn through the selected microphone and speaker;
3. physical acoustic barge-in/echo rejection in the intended room;
4. a real GitHub Pages publish to a repository explicitly named and confirmed
   by the user;
5. real SQL, sensors, robot actuators, booking services, or other third-party
   integrations after their adapters and credentials are supplied.

## 5. Traceability rule

Every new capability must have (a) a named requirement, (b) an offline test
that can run without secrets or network access, and (c) an external acceptance
test or explicit limitation when the capability depends on hardware, provider
availability, or an irreversible side effect. A green offline test means the
contract works; it does not turn an unrun provider/device gate into evidence.

