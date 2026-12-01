# ANITS Prompt Automation Challenge

A production-oriented, security-hardened Python and LangChain LCEL automation framework built for the **ANITS Prompt Automation Challenge**. It evaluates AI and quantum automation across medium- and high-criticality domains using structured Pydantic v2 outputs, Google Gemini integration (`langchain-google-genai`), Tenacity retry policies, defense-in-depth input/output validation, execution telemetry, and automated Markdown/JSON report generation.

---

## Problem Statement

The challenge evaluates prompt engineering, software architecture, reliability, and technical accuracy across three distinct domain tasks:

1. **Task 1 — E-Commerce Automation (Medium Criticality):** Can medium-criticality e-commerce tasks be automated with AI? Covers feasibility, >=5 concrete use cases, >=5 risks with impact and mitigations, human approval gates, a real-world example, and a final recommendation.
2. **Task 2 — Medical Automation (High Criticality):** Can high-criticality medical tasks safely be automated with AI? Requires **exactly 5** advantages, **exactly 5** disadvantages, clinical risks, hallucination/bias analysis, PHI data privacy, a Doctor-in-the-Loop architecture with human verification, emergency escalation, and clinical validation—never positioning AI as an autonomous replacement for physicians.
3. **Task 3 — Quantum Computing vs. AI Across Criticality Levels:** Analyzes quantum bits vs. classical bits, superposition, entanglement, interference, canonical algorithms, hardware limits, low/medium/high-criticality workloads, **exactly 5** comparison dimensions, hybrid quantum-classical approaches and limits, and why ordinary text processing and sorting remain optimal on classical computers.

---

## Architecture

```text
ANITS_Prompt_Automation/
├── main.py                        # CLI entrypoint (--all, --task, --mock, --check-model)
├── requirements.txt               # Runtime and test dependencies
├── pyproject.toml                 # Project metadata and pytest configuration
├── .env.example                   # Environment variable template
├── .gitignore                     # Secret, venv, cache exclusions
├── README.md                      # Project documentation
├── SUBMISSION_GUIDE.md            # Step-by-step evaluator guide
├── src/
│   ├── config.py                  # .env loading, model validation, API key & secret backend config
│   ├── secrets.py                 # Pluggable secret providers (env, file, HashiCorp Vault, AWS Secrets Manager)
│   ├── exceptions.py              # Typed domain/API/security/parsing exceptions with structured context
│   ├── llm.py                     # Cached ChatGoogleGenerativeAI factory, error mapping, Tenacity backoff
│   ├── orchestrator.py            # Parallel/sequential task execution, metrics capture, artifact export
│   ├── schemas.py                 # Strict Pydantic v2 schemas & domain invariants
│   ├── security.py                # Unicode normalization, input limits, injection heuristics, masking, output checks
│   ├── prompts/
│   │   ├── task1_prompt.py        # Cached 9-section ChatPromptTemplate for Task 1
│   │   ├── task2_prompt.py        # Cached 9-section ChatPromptTemplate for Task 2
│   │   └── task3_prompt.py        # Cached 9-section ChatPromptTemplate for Task 3
│   ├── chains/
│   │   ├── base.py                # Shared LCEL execution engine, response caching, phase profiling
│   │   ├── ecommerce.py           # Task 1 LCEL chain & deterministic mock builder
│   │   ├── medical.py             # Task 2 LCEL chain & deterministic mock builder
│   │   └── quantum.py             # Task 3 LCEL chain & deterministic mock builder
│   └── utils/
│       ├── cache.py               # Two-tier (in-memory LRU + persistent disk JSON) TTL cache
│       ├── logger.py              # Structured logger with SecretMaskingFilter
│       ├── metrics.py             # Thread-safe timing, token usage, cache hit, and phase profiler metrics
│       └── exporter.py            # Markdown & JSON report writers
├── tests/
│   ├── conftest.py                # Autouse environment & cache isolation fixture
│   ├── test_schemas.py            # Pydantic v2 bounds & safety invariants
│   ├── test_security.py           # Unicode normalization, injection heuristics, secret providers, leak checks
│   ├── test_performance.py        # Concurrency speedup, LRU/TTL caching, client reuse, and CLI profiling
│   ├── test_task1.py              # Task 1 prompt, mock, and malformed output tests
│   ├── test_task2.py              # Task 2 exact-5 & non-autonomous safety tests
│   ├── test_task3.py              # Task 3 exact-5 dimensions & quantum accuracy tests
│   └── test_integration.py        # Config, Tenacity retries, fail-closed live errors, CLI
├── reports/                       # Generated .md and .json artifacts
└── .github/workflows/tests.yml    # GitHub Actions CI workflow
```

### Data & Control Flow

1. **CLI & Config (`main.py`, `src/config.py`)** loads `.env` without overriding explicit environment variables, validates `GEMINI_MODEL` (rejecting deprecated identifiers), and resolves `GOOGLE_API_KEY` (primary) or `GEMINI_API_KEY` (fallback).
2. **Security Gate (`src/security.py`)** validates untrusted user context length, strips forbidden control characters, screens prompt-injection heuristics, and wraps context inside escaped `<untrusted_user_input>` delimiters.
3. **LCEL Execution (`src/chains/base.py`, `src/llm.py`)** composes `ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output(Schema, method="json_schema", include_raw=True)`. Tenacity retries only transient errors (`LLMNetworkError`, `LLMTimeoutError`, `LLMRateLimitError`, 5xx) with exponential backoff + jitter, while permanent errors (`LLMAuthenticationError`, `LLMModelNotFoundError`, `StructuredOutputError`) fail immediately without silent mock fallback.
4. **Validation & Export (`src/schemas.py`, `src/utils/exporter.py`)** enforces Pydantic invariants and safety rules, extracts token metadata when returned by the API, and writes Markdown and JSON reports under `reports/`.

---

## Technologies

- **Python 3.11+** (tested on Python 3.14.7)
- **LangChain & LangChain Core** (`LCEL`, `ChatPromptTemplate`, `Runnable`)
- **langchain-google-genai** & **google-genai** (Google Gemini API)
- **Pydantic v2** (strict schemas, `model_validator`, JSON Schema generation)
- **Tenacity** (exponential backoff with jitter for transient API failures)
- **python-dotenv** (`.env` configuration management)
- **Pytest** (automated unit and integration testing)

---

## Installation

```bash
cd ANITS_Prompt_Automation
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Environment Setup

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Configure your credentials and model in `.env`:

- `GOOGLE_API_KEY` — Primary Google Gemini API key.
- `GEMINI_API_KEY` — Documented fallback key supported by `langchain-google-genai` and `google-genai` when `GOOGLE_API_KEY` is unset.
- `GEMINI_MODEL` — Configurable model identifier (default: `gemini-2.5-flash`). You can change this in `.env` without editing any source code (for example, to `gemini-3.1-pro-preview` or a newer Gemini 4 model identifier if accessible to your account). Deprecated identifiers (`gemini-pro`, `gemini-1.0-pro`, `gemini-1.5-*`) are rejected.

Verify live account access to your configured `GEMINI_MODEL` before running live tasks:

```bash
python main.py --check-model
```

---

## Execution Commands

### Offline Deterministic Mock Mode (No API Key Required)

```bash
python main.py --all --mock
```

Run individual tasks in mock mode:

```bash
python main.py --task 1 --mock
python main.py --task 2 --mock
python main.py --task 3 --mock
```

### Live Gemini API Mode (Requires `GOOGLE_API_KEY` or `GEMINI_API_KEY`)

```bash
python main.py --all
python main.py --task 1
python main.py --task 2
python main.py --task 3
```

Optional flags:

- `--context "<supplemental text>"` — Passes supplemental context through the security validation pipeline.
- `--output-dir <path>` — Custom output directory for reports (default: `reports/`).
- `--sequential` — Run tasks sequentially instead of the default parallel `ThreadPoolExecutor`.
- `--no-cache` — Bypass the in-memory and disk response cache as well as LangChain `InMemoryCache`.
- `--clear-cache` — Clear cached responses before executing tasks.
- `--profile` — Run `cProfile` around task execution and print top cumulative hotspots.

---

## Testing

Run the full automated test suite:

```bash
pytest
```

The test suite verifies:
- Strict Pydantic v2 validation for all 3 tasks (including exact-5 medical advantages/disadvantages and exact-5 quantum comparison dimensions).
- Security controls (missing/oversized inputs, injection heuristics, delimiter breakout prevention, secret masking in logs/errors, output secret leakage detection).
- Malformed LLM output rejection (`parsing_error`, wrong type, schema violations).
- Tenacity retry counts on transient failures and zero retries on authentication errors.
- Honest live failure behavior (missing keys or rate-limit errors fail explicitly and never substitute mock outputs).
- End-to-end report generation and CLI behavior.

---

## Output Examples

Running `python main.py --all --mock` prints a status summary table and generates all five artifacts in `reports/`:

```text
=== ANITS Prompt Automation Execution Summary ===
Run ID        : be29e682-a16a-439b-a3c2-1fdc42b68e19
Total Duration: 10.10 ms
--------------------------------------------------------------------------------------
Task                     Mode   API Status       Validation  Retries  Duration(ms)
--------------------------------------------------------------------------------------
1: ecommerce_automation  mock   mock_not_called  passed      0        0.67
2: medical_automation    mock   mock_not_called  passed      0        0.19
3: quantum_vs_ai         mock   mock_not_called  passed      0        0.26
--------------------------------------------------------------------------------------
Generated Artifacts:
  - reports/task1_ecommerce.md
  - reports/task2_medical.md
  - reports/task3_quantum.md
  - reports/execution_metrics.json
  - reports/submission_package.json
```

When live mode is run without an API key, the CLI fails honestly with a non-zero exit code:

```text
[EXECUTION FAILED] ConfigurationError: Missing Gemini API credentials. Set GOOGLE_API_KEY (primary) or GEMINI_API_KEY (fallback) in your environment or .env file, or run with --mock for offline deterministic verification.
```

---

## Security

- **Defense-in-Depth Input Validation:** Inputs are checked for type, null bytes, control characters, and maximum length (`MAX_INPUT_LENGTH`).
- **Prompt Injection Heuristics (Explicitly Scoped):** Heuristic/regex detection screens common override, extraction, delimiter-breakout, and code-execution lures. Because regex heuristics alone are **not** complete protection against prompt injection, the framework combines them with trusted-system vs. delimited `<untrusted_user_input>` separation, strict JSON-schema output constraints, and zero execution of generated code.
- **Secret Protection:** API keys are stored in `SecretStr`, never hardcoded, never committed (`.env` is gitignored), and masked in logs (`SecretMaskingFilter`), exception messages (`safe_error_message`), and validated outputs (`validate_output_safety`).

---

## Limitations

- **Live API Key Required for Live Inference:** Without a configured `GOOGLE_API_KEY` or `GEMINI_API_KEY`, only `--mock` execution and unit/integration tests run; live mode will intentionally fail with `ConfigurationError`.
- **Model Availability Depends on Account Tier:** Whether a specific model (such as a Gemini 4 candidate or `gemini-3.1-pro-preview`) is accessible depends on the caller's Google AI / Vertex account permissions; use `python main.py --check-model` to verify.
- **Heuristic Injection Limits:** Novel adversarial phrasing not matching known patterns can still reach the model, which is why strict schema enforcement and output validation remain essential backstops.
