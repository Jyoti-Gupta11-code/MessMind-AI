# MessMind AI

MessMind AI helps hostel dining teams track recurring complaints, investigate patterns and review draft recommendations. Run the dashboard locally with synthetic feedback or use the command line to manage a separate SQLite register.

## Key features

- Record complaints, filter by date and flag categories that meet a recurrence threshold.
- Track review status and inspect the evidence behind draft reports.
- Search PDF and text references locally and follow citations back to their sources.
- Compare investigation strategies and run 19 offline evaluation scenarios.

## Technology stack and architecture

The HTML, CSS and JavaScript dashboard talks to a Python HTTP server on the same loopback address. The CLI and dashboard share Python analysis modules. SQLite stores complaints and review state. The knowledge base uses pypdf and NumPy for local retrieval. Mock providers support offline testing. Optional live CLI reports use the OpenAI Python SDK with Groq.

~~~text
Browser -> dashboard.py -> Python analysis and reporting -> SQLite
CLI     -> messmind.py  -> shared analysis and reporting
                            |-> local document index
                            |-> mock provider or optional Groq CLI adapter
~~~

## Installation on Windows

Use Git and Python 3.13 in PowerShell. No Node.js build step is required.

~~~powershell
git clone https://github.com/Jyoti-Gupta11-code/MessMind-AI.git
cd MessMind-AI
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B dashboard.py --open
~~~

The dashboard creates its own sample database on first launch. Stop it with Ctrl+C. For the shorter commands below, activate the environment with `.\.venv\Scripts\Activate.ps1` or use the virtual environment's Python executable directly.

## Environment variables

Offline use requires no credentials. For optional live CLI use, copy `.env.example` to `.env` if you do not already have one. Set `GROQ_API_KEY` privately and choose an available `GROQ_MODEL`. Keep local databases, documents and credentials out of Git.

## Local testing dashboard

```powershell
.\.venv\Scripts\python.exe -B dashboard.py --open
```

The command starts one loopback server for the existing Python backend and the new browser frontend. Open the printed URL, normally http://127.0.0.1:8765/. Use Ctrl+C in the server terminal to stop it. If the starting port is occupied, the server tries the next ports and prints the one it bound. The dashboard itself needs no new dependency or Groq credential.

The dashboard uses the separate Git-ignored `work/local-dashboard/messmind.sqlite3` file. The seed is idempotent and preserves practice edits across restarts. Use Overview for counts and structured mock reports, Complaints for sample feedback and reviews, Investigations for one-tool, plan, and adaptive runs, Autonomy for explicit polls and safety controls, and Reports & logs for saved drafts, approval records, and activity. Simulating the next weekly poll advances the scheduler clock for that single action on the sample database. It may queue or process eligible work according to existing queue order and budgets. No background scheduler runs. All browser inference is mocked and no approved proposal executes an external action.

## Phase 11 Knowledge Base

Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` if the new local dependencies are absent. Start the dashboard with the command above. Open **Knowledge Base** and click **Fetch Official FSSAI Documents** to synchronize the approved manifest, or run `.\.venv\Scripts\python.exe -B -m knowledge_base sync`. Fetch requires internet access. Retrieval does not.

The Git-ignored `knowledge_base/documents/` directory stores source files by SHA-256 checksum. `knowledge_base/index.sqlite3` stores document metadata, page and section hints, chunks, the NumPy vector index, and synchronization outcomes. SHA-256 plus source and chunk settings prevents repeat indexing. Uploaded PDF or UTF-8 text is labeled institutional, sample, or unverified. Uploads do not become official sources. A scanned document needs a searchable PDF or OCR text before indexing. Local fallback: `python -B -m knowledge_base upload "C:\\path\\document.pdf"`.

Search uses a locally trained TF-IDF latent semantic model and cosine similarity. Defaults are 140 words per chunk, 25-word overlap, Top-K 4, and minimum score 0.12. Chunking keeps each passage within a PDF page. Page numbers are physical PDF page numbers. Scores are ranking signals. There are no remote embedding calls. Routine fetches reuse checksum-verified local PDFs. Use **Refresh from FSSAI** or `python -m knowledge_base sync --refresh` to check upstream copies explicitly. The cold-food complaint count covers all meals because the register lacks a verified meal-period field.

Use **Investigate cold food** for verified SQLite statistics, dated historical observations, and locally composed source-linked recommendations. **Save grounded report** records it for the existing review and approval workflow. Single-tool, plan, and adaptive questions mentioning references can attach the same local evidence. Mock autonomous reports can attach reference evidence during explicit polls. Ordinary authorized live CLI workflows remain available. Retrieved text stays local and is joined to the existing validated draft by the application. The document index is not a regulatory compliance engine. Compare [current FSSAI amendments](https://fssai.gov.in/food-law/regulations/amendments/licensing-registration) before operational use.

## Phase 12 Evaluation & Safety

Start the local dashboard, open **Evaluation & Safety**, and click **Run Evaluation**. The app builds a fresh temporary synthetic complaint database and a labeled three-passage index for the 19 scenarios. Review each expected result, observed result and explanation. **Past runs** shows the last ten runs from `work/local-dashboard/evaluation.sqlite3`. The CLI equivalent is `python -B evaluation.py`.

The run measures retrieval against labeled examples, verifies trusted counts and citation provenance, and exercises tool permissions, budgets, emergency stop and human approval. An expected rejection counts as a pass. The benchmark does not edit complaint records or refresh the official index. Local search and end-to-end times are measured. Answer relevance and faithfulness are unmeasured until someone reviews claims against the question and sources.

The CLI has a separate single-request Groq synthesis probe for use only after explicit approval and account model verification. It pairs local fixture retrieval with one Groq synthesis using synthetic SQLite aggregates, with zero retries and a bounded response. It reports actual usage, latency and estimated cost when the adapter has them. Source text stays local. This probe cannot measure whether Groq uses document passages to support its answer. The browser offers only offline evaluation.

## Run the demonstration

From the project folder in PowerShell:

```powershell
python messmind.py seed-demo
python messmind.py list --start 2026-12-02 --end 2026-12-02
python messmind.py analyze
python -B -m unittest -v
```

Each invocation opens and closes the database independently. The default database is `messmind.sqlite3` beside the script. Use `--db` before the command to choose a separate file. The parent directory must exist.

## Start with a separate database

Use a new filename if you have already run this example.

```powershell
python messmind.py --db work/example.sqlite3 list
python messmind.py --db work/example.sqlite3 seed-demo
python messmind.py --db work/example.sqlite3 analyze --threshold 2
python messmind.py --db work/example.sqlite3 review cold_food in_review
python messmind.py --db work/example.sqlite3 analyze
python messmind.py --db work/example.sqlite3 seed-demo
python messmind.py --db work/example.sqlite3 add oily_food --description "Synthetic report for practice."
```

Categories are normalized to lowercase-style keys with underscores between words. Descriptions are optional. Date bounds use inclusive UTC calendar dates in YYYY-MM-DD format and work with `list` and `analyze`.

## Database structure

| Table | Stored fields |
| --- | --- |
| `complaints` | Unique integer ID, category, optional description, UTC timestamp |
| `reviews` | Category key, latest status, UTC update timestamp |
| `seed_batches` | Unique identifier for each imported demo batch |

Complaint analysis flags categories at or above the selected threshold, which defaults to two. A flagged category without a saved review displays `pending (default)`. Use `review` to persist a status for an existing category. Supported statuses are `pending`, `in_review`, and `resolved`. Status applies across date ranges. The current flag is recalculated from the selected records.

See LEARNING.md for system design, ROADMAP.md for scope, and PROGRESS.md for verification.

## Groq configuration

| Environment variable | Purpose |
| --- | --- |
| `GROQ_MODEL` | Configurable model ID. Proposed value in `.env.example` is `openai/gpt-oss-20b`. |
| `GROQ_API_KEY` | Runtime bearer credential for the Groq adapter. Keep it out of source, logs, and version control. |

Groq publicly lists GPT-OSS-20B and supports strict JSON-schema output for it. Account-specific access still requires confirmation. Billing and live requests require explicit learner approval. [Model card](https://console.groq.com/docs/model/openai/gpt-oss-20b) · [Structured outputs](https://console.groq.com/docs/structured-outputs)

## Phase 3 report

```powershell
python -B messmind.py report
python -B messmind.py report --start 2026-12-02 --end 2026-12-02
python -B -m unittest -v
```

The report defaults to an offline mock, even when the environment contains a key. It shows verified counts and flags followed by a draft narrative and suggested actions. It accepts the same date and threshold options as analysis. An empty result skips report generation.

Run `python setup_groq.py --check` to check configuration without a network request. Process variables take precedence over the local file.

Before making an approved live request, verify the exact model is available to the active account in Groq Console. The CLI requires `report --live --approve-paid-request --verified-model openai/gpt-oss-20b`. The model flag records operator verification. The SDK sends the key as a bearer credential to the configured Groq endpoint. [OpenAI compatibility](https://console.groq.com/docs/openai)

Only category labels and aggregate evidence are sent in the live path. Keep sensitive information out of category names. The adapter makes one attempt by default and uses an SDK timeout and an output token cap. Exact totals, counts, and flags shown in the report come from Python. The report validator checks the model's structured statistics against that same evidence before displaying the draft.

## Phase 4 API communication

The default report is still offline. The live approval flags still apply. A live run makes one attempt by default. If the operator explicitly approves additional rate-limit attempts, add `--max-retries N` to the approved live command. The allowed range is 0 through 3. SDK retries are disabled.

Only HTTP 429 can trigger a retry. Delays double from one second. A valid Retry-After value is a minimum wait. If that wait exceeds the configured limit, the report stops. Authentication and permissions errors, server failures, and timeouts stop after the current attempt. [Groq rate limits](https://console.groq.com/docs/rate-limits)

| Optional setting | Default |
| --- | --- |
| `GROQ_TIMEOUT_SECONDS` | 30-second SDK timeout per attempt, configurable from 0.1 to 120 |
| `GROQ_MAX_RETRY_WAIT_SECONDS` | 15 seconds maximum per delay, configurable from 0 to 60 |
| `GROQ_INPUT_USD_PER_MILLION` and `GROQ_OUTPUT_USD_PER_MILLION` | 0.17 and 0.36 for the default model, verified December 8, 2026 |

Process environment values take precedence over local .env values. Configure both price overrides together. Other models have no default estimate. The estimate uses reported input and output tokens at the configured rates and does not account for caching, tier discounts, or taxes. [Groq model pricing](https://console.groq.com/docs/models)

The ignored `api_activity.jsonl` file is written beside the database. Mock reports record mode, validation outcome, and elapsed time. Live reports also record one event per network attempt with status, timing, retry delay, usage when supplied, and estimated cost when pricing is available. A local report ID correlates events. Credentials, raw headers, prompts, complaint data, provider error bodies, and generated text stay out of the log.

Run the complete offline test suite with `.venv\Scripts\python.exe -B -m unittest -v`.

## Phase 5 prompt strategies

Run `python -B messmind.py compare-prompts` for an offline comparison using a temporary in-memory SQLite database with cold food 12, repetitive menus 8, and oily food 5. The command compares template composition and validates each deterministic mock response. It does not measure model quality.

Run `python -B messmind.py report --prompt-strategy few-shot` to try a template with the default mock, or use the default grounded strategy. Other strategies are basic, role-based, zero-shot, one-shot, and context-aware. The report and activity log identify prompt version and strategy.

Trusted role, policy, task, and examples occupy separate sections in the system message. Groq receives date-filtered aggregates in the data message. Raw descriptions stay local. Unknown category names become temporary labels in the provider payload while the terminal still shows the original SQLite categories. The existing report validation checks counts and flags. A fixed evidence note explains that complaints alone cannot establish causes, severity, or outcomes.

## Phase 6 structured reports

Run `python -B messmind.py report --format json` to export the locally validated report. The default remains the human-readable report, and both formats default to the offline mock. Report schema version 2.0.0 is independent of prompt version 3.0.0.

| Category field | Contract |
| --- | --- |
| `category` | Exact category from the current SQLite result. Custom names use opaque labels during inference and are restored locally. |
| `count`, `flagged` | Integer and Boolean verified against SQLite and the active threshold |
| `priority` | `review_required` for flagged rows or `routine` otherwise |
| `supporting_evidence` | Required object with source `sqlite_complaint_count` and a verified integer `report_count` |
| `review_status` | `pending`, `in_review`, `resolved`, or `none`, checked against saved state and the existing fallback |
| `possible_causes` | List of up to three draft questions. An empty list is valid. |
| `recommended_action` | One brief draft recommendation for the category |

The schema requires every field and forbids extra properties. Local checks cover syntax, shape, agreement with SQLite, and application rules. Report priority represents a frequency-based review queue and says nothing about hygiene severity. Causes and actions require human review. No tools execute from these records.

Run `python -B messmind.py demo-structured` for synthetic acceptance and rejection cases. A model refusal or incomplete reply fails the report and does not trigger another request. Groq documents strict JSON Schema support for the configured model. [Groq structured outputs](https://console.groq.com/docs/structured-outputs)

## Phase 7 read-only investigations

```powershell
python -B messmind.py demo-tools
python -B messmind.py investigate "Why are students repeatedly complaining about cold food?" --as-of 2026-12-08
```

The demo uses an in-memory synthetic SQLite database. Investigation uses the selected existing database in read-only mode, emits JSON, and defaults to mock selection and synthesis. The exclusive UTC as-of date defaults to the current UTC date. Trend comparisons use the seven complete UTC dates before that cutoff and the preceding seven. Other tools accept a lookback of one to ninety days.

The registry provides complaint statistics, dated complaint history, recurring issues, unresolved category reviews, and trend comparison. It allows the three built-in categories or all three together. History returns up to twenty recent date/category records and exact aggregates. Complaint descriptions, student identifiers, and SQL are excluded from model inputs and tool arguments.

An approved live investigation requires `--live --approve-paid-requests --verified-model openai/gpt-oss-20b`. This explicitly authorizes at most two requests with zero retries. The first permits one optional function suggestion. If there are results to summarize, the second sends the application-owned observation in JSON and requests a strict report without tools. The app validates proposed names and arguments before SQLite access and checks the final report against the same data returned by the tool. No-tool and empty-result paths skip synthesis. Logs distinguish selection, tool outcome, and synthesis without recording arguments, questions, or observations. [Groq local tool calling](https://console.groq.com/docs/tool-use/local-tool-calling) · [Groq structured outputs](https://console.groq.com/docs/structured-outputs)

## Phase 8 plan and execute

```powershell
python -B messmind.py demo-plans
python -B messmind.py plan-investigation "Investigate recurring menu complaints and suggest improvements." --as-of 2026-12-08
```

The demo uses synthetic in-memory SQLite data. The planned investigation command opens the selected existing database in read-only mode and defaults to a mock planner and mock synthesis. It emits the validated plan, ordered step states, observations, evidence limits, and the final draft as JSON. A rejected or incomplete run exits with code 2 and omits a draft.

The planner proposes a goal, registered tools, typed arguments, declared dependencies, expected output kinds, limits, and a completion source. The application validates the whole graph before executing any read. A category reference such as `from:history` binds only the top category from that step's verified result. All steps share one SQLite read snapshot. Monthly comparisons use the same number of complete UTC dates from the start of each month and report exact bounds.

| CLI budget flag | Default | Maximum |
| --- | ---: | ---: |
| `--max-tool-calls` | 4 | 5 |
| `--max-api-calls` | 2 | 2 |
| `--max-tokens` | 24,000 | 32,000 |
| `--max-cost-microusd` | 8,000 (USD 0.008) | 10,000 (USD 0.01) |
| `--max-seconds` | 20 | 60 |

Live mode requires `--live --approve-paid-requests --verified-model openai/gpt-oss-20b`. This authorizes only the bounded, zero-retry plan and synthesis requests. Before each request, MessMind reserves a conservative input estimate and a capped completion allowance, then estimates cost at configured Groq rates. It reconciles with returned usage and retains the reservation when usage is absent. The wall-clock deadline gates dispatch and is checked after requests. SQLite reads can be interrupted at the deadline and the SDK network timeout is reduced to the remaining time. A request already accepted by the provider may still finish or be billed. Mock requests consume simulated request slots and incur zero API tokens or charges. [Groq API reference](https://console.groq.com/docs/api-reference) · [Groq pricing](https://console.groq.com/docs/models)

## Phase 9 adaptive agent

```powershell
python -B messmind.py demo-agent
python -B messmind.py agent-investigate "Investigate why cold food complaints are increasing." --as-of 2026-12-08
```

The first command runs a synthetic in-memory demonstration. The second reads the selected existing database in read-only mode and uses the offline mock by default. The runtime defines the category, comparison window, and required evidence from supported question patterns. It gives the selector the current verified observations and missing goals, then validates its next read, finish, or stop proposal. One read snapshot covers all iterations. Failed or empty reads can lead to another authorized read, subject to recovery limits. An exact repeated call or an invalid proposal terminates the run. Goal completion prevents extra tool reads.

Defaults are six decision iterations, four tool calls, two recoveries, seven API slots, 24,000 estimated tokens, US$0.008 estimated cost, and twenty seconds. Use the shared Phase 8 flags plus `--max-iterations` and `--max-recoveries`. The adaptive command permits at most seven iterations and eight API slots, while the Phase 8 command still caps API calls at two. Live mode requires `--live --approve-paid-requests --verified-model openai/gpt-oss-20b` and consumes only the configured budget with SDK retries disabled.

JSON output includes the structured action trace, verified observations, completion status, and budget usage. Incomplete runs preserve partial findings, omit a draft, and exit with code 2. Activity logs store safe transition metadata and timing without questions, arguments, observations, credentials, or private reasoning. The agent does not run in the background and its state is local to the request.

## Phase 10 supervised autonomy

Run `python -B messmind.py demo-autonomy` for a simulation in temporary SQLite databases. It uses mock inference and a simulated clock.

| Trigger | Behavior |
| --- | --- |
| Weekly | At the configured UTC weekday and time, queue one report for the preceding seven complete UTC dates. Default is Monday at 09:00 UTC. |
| Recurring threshold | On a scheduler poll, queue one investigation per episode when a built-in category exceeds the configured count across the current UTC date and the preceding six. Default threshold is three. |
| Serious hygiene | `add serious_hygiene` or `add CATEGORY --serious-hygiene` immediately creates a pending local human review in the complaint transaction, even with autonomy disabled or stopped. The explicit categories `food_contamination`, `pest_in_food`, and `suspected_foodborne_illness` also trigger it. |
| Manual | `autonomy manual --category cold_food` queues one task per category per UTC day and polls once. Manual work is permitted while automatic triggers are disabled. |

The scheduler starts disabled and has no live API mode. `autonomy configure` accepts `--weekday` (Monday=0), `--weekly-time HH:MM`, `--recurring-threshold`, and `--daily-attempts`. In separately authorized operator use, `autonomy enable` permits automatic triggers and `autonomy run` polls in the foreground. `autonomy tick` polls once. No background service or recurring OS job is installed.

SQLite stores queue state, attempt reservations, reports, and audit events. Unique trigger keys prevent duplicate jobs and a single active lease prevents overlapping claims. A restart can recover an expired lease. Each job has at most two attempts and incomplete runs retry once after sixty seconds. A stale worker cannot save a report. The default daily cap is four reserved attempts, including failures and recoveries. Each reservation covers up to four tool calls, six mock request slots, six iterations, two recoveries, twenty seconds, and the existing token and estimated-cost limits. Actual API spend and token use are zero in the scheduler.

`autonomy disable` pauses automatic work. `autonomy stop` persists the emergency stop, cancels queued jobs, and prevents a running job from publishing. `autonomy reset-stop` clears the stop with automation still disabled. The local hygiene queue remains available. Inspect `autonomy status`, `autonomy reports --id ID`, `autonomy hygiene`, or `autonomy audit`.

To record a human decision on a report, use `autonomy propose REPORT_ID external_communication` or `operational_change`, then `autonomy decide APPROVAL_ID approved` or `rejected`. Approving records the decision. The application has no messaging or operational execution path. Hygiene reviews can be acknowledged with `autonomy acknowledge-hygiene COMPLAINT_ID`. The hygiene event is a local flag and depends on a recognized category or explicit marking.
