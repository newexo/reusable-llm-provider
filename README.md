# reusable-llm-provider

A reusable provider abstraction layer for large language model APIs. It exposes a uniform interface over multiple backends so application code can stay agnostic to the specific SDK, authentication mechanism, or response format of each provider.

## Scope

This package is deliberately tiny. It exists to hold the handful of conventions
that every project talking to an LLM would otherwise rewrite — where credentials
come from, which sampling and reasoning parameters are safe to send to which
generation of model, how structured output is validated, and which vendor SDKs
get installed. Nothing more.

So it carries none of the scaffolding an application accumulates: no data
directory, no path helpers, no configuration files, no global state, no logging
setup, no CLI. The package is four modules, and a consumer's only entry points
are `LLMConfig`, `create_provider`, and the two methods below.

That is also why the layout departs from the canonical project template used
across these repositories. The template assumes a data-science project with
data to address on disk; this one has no data, so the helpers that would address
it are absent rather than present and unused.

## Public Contract

Every provider implements the same `LLMProvider` protocol with two methods:

- `invoke(prompt) -> str` — free-form text generation.
- `invoke_structured(prompt, output_model) -> BaseModel` — typed output. The caller supplies a Pydantic model class as `output_model` and receives a validated instance of that exact class.

The Pydantic model is the public contract. Whether a backend reaches that result via native JSON-schema decoding, tool calling, constrained decoding, text extraction, or framework mediation is an internal implementation detail. The package always re-validates the candidate against the requested `output_model` locally before returning, so the guarantee rests on local type safety rather than vendor promises.

## Supported Providers

- **Anthropic** — Claude models via the `anthropic` SDK.
- **OpenAI** — GPT models via the `openai` SDK.
- **Vertex AI** — Google Gemini models via the unified `google-genai` SDK with Vertex AI endpoints.
- **Ollama** — Local models via `langchain_ollama`, suitable for offline or self-hosted inference.

## Installation

**Backends are optional, and a bare install brings none.** Each vendor SDK lives
behind an extra, so a consumer installs only the backend it uses:

| Extra | Installs |
|-------|----------|
| `anthropic` | `anthropic`, `langchain-anthropic` |
| `openai` | `openai`, `langchain-openai` |
| `vertex` | `google-genai`, `langchain-google-genai` |
| `ollama` | `langchain-ollama` |
| `all` | all of the above |

Install from the GitHub repository using Poetry, naming the extras you need:

```toml
[tool.poetry.dependencies]
reusable-llm-provider = {git = "https://github.com/newexo/reusable-llm-provider.git", tag = "v0.9.1", extras = ["anthropic"]}
```

Or with pip:

```bash
pip install "reusable-llm-provider[anthropic] @ git+https://github.com/newexo/reusable-llm-provider.git@v0.9.1"
```

Several extras may be combined: `extras = ["anthropic", "ollama"]`. Use `all` if
the install size and startup cost do not matter to you — but prefer naming the
backends you actually use, since that is the point of the extras.

### Upgrading from 0.6.x

Vendor backends became optional extras in 0.7.0, which is a breaking change for
installs that did not name an extra. See the [0.7.0 release note](docs/releases/v0.7.0.md).

## Configuration

The package follows an **explicit credential injection** pattern. `LLMConfig` accepts credentials directly, so calling code is in full control of where those credentials originate — environment variables, secret managers, configuration files, or test fixtures.

For the common case of reading credentials from environment variables, convenience factories are provided:

```python
from reusable_llm_provider.config import (
    create_anthropic_config,
    create_openai_config,
    create_vertex_config,
    create_ollama_config,
)

# Reads ANTHROPIC_API_KEY from the environment
config = create_anthropic_config()

# Reads OPENAI_API_KEY and OPENAI_ORGANIZATION from the environment
config = create_openai_config(model="gpt-5.4-nano", temperature=0.2)

# Reads VERTEX_PROJECT_ID and VERTEX_LOCATION from the environment
config = create_vertex_config()

# Ollama requires no credentials
config = create_ollama_config(model="llama2")
```

Every credential may also be passed directly, in which case the argument wins
and the environment is the fallback:

```python
# A project and region chosen per call, not per process
config = create_vertex_config(
    project_id="video-summaries",
    location="us-west1",
)

# Mixed: an explicit region, VERTEX_PROJECT_ID still from the environment
config = create_vertex_config(location="us-west1")

config = create_anthropic_config(api_key=secrets.lookup("anthropic"))
config = create_openai_config(api_key=..., organization=...)
```

Each credential falls back independently, so passing one never discards the
others. This matters most for Vertex: model availability, quota and billing all
vary by region, and work that must not share a billing or audit trail needs a
different project — none of which is an ambient fact about the process.

The package does **not** load `.env` files or read environment variables other
than through these factories, and never on its own initiative. Callers that wish
to use `.env` files should invoke `python-dotenv` in their own application code
before constructing a config.

### Direct Construction

For full control over credential sources, `LLMConfig` may be instantiated directly:

```python
from reusable_llm_provider.config import LLMConfig, LLMProviderType

config = LLMConfig(
    provider=LLMProviderType.ANTHROPIC,
    model="claude-haiku-4-5-20251001",
    temperature=0.0,
    max_tokens=1000,
    anthropic_api_key="sk-ant-...",
)
```

### Controlling Reasoning

Reasoning models spend `max_tokens` on thinking *and* output from one shared
budget. A caller who sizes `max_tokens` for the expected output can therefore
receive a truncated answer, or none at all, because the model spent the budget
reasoning first.

The `thinking` parameter controls this:

| Value | Meaning |
|-------|---------|
| `None` (default) | Send nothing; the provider's own default applies |
| `"off"` | Ask the provider not to reason |
| `"auto"` | Let the provider decide |
| a positive `int` | A reasoning token budget, where the provider accepts one |

```python
# Sized for the output alone, with reasoning turned off
config = create_anthropic_config(model="claude-opus-5", max_tokens=300, thinking="off")
```

The default is `None`, so existing callers are unaffected. Disabling by default
was considered and rejected: the off switch is itself refused by some models
(`reasoning_effort` is a 400 on `gpt-4o` and `gpt-4o-mini`), so sending it
unconditionally would break those callers.

Support varies **by model, not just by provider** — and so does the shape of
the parameter. `claude-opus-5` accepts `"off"` and `"auto"` but rejects an
integer budget; `claude-haiku-4-5` accepts `"off"` and a budget but rejects
`"auto"`. The library keeps no capability table and does not guess: it sends
what you ask for and lets the provider's own error reach you, which names the
alternative. An integer budget is refused up front for OpenAI and Ollama, whose
controls have no token-budget form at all.

`"auto"` currently behaves exactly like `None`, because no provider requires an
explicit "you decide" signal. It exists so intent can be recorded in code.

## Usage

```python
from pydantic import BaseModel, Field

from reusable_llm_provider.config import create_anthropic_config
from reusable_llm_provider.providers import create_provider


class Town(BaseModel):
    name: str = Field(description="The town's proper name.")
    population: int = Field(description="Approximate number of residents.")


config = create_anthropic_config()
provider = create_provider(config)

text = provider.invoke("Describe a market town in two sentences.")
print(text)

town = provider.invoke_structured(
    "Invent a small fictional market town.",
    output_model=Town,
)
print(town.name, town.population)
```

The same pattern applies to every supported provider; only the factory function changes.

### Error Handling

All provider methods raise `LLMGenerationError` (or a subclass) on failure:

| Exception                          | Meaning                                                                 |
|------------------------------------|-------------------------------------------------------------------------|
| `LLMTransportError`                | Request failed before content was produced (network, auth, rate limit). |
| `LLMProviderGenerationError`       | Provider responded but indicated a generation-side failure or refusal.  |
| `StructuredOutputValidationError`  | Content was returned but did not validate against the requested model.  |
| `LLMGenerationError`               | Base class; raised for any failure not classified above.                |

These cover generation. A backend whose extra was never installed fails earlier
than that — `create_provider` raises `MissingBackendError`, which subclasses
`ImportError` rather than `LLMGenerationError`, because nothing was ever sent.
See [Installation](#installation).

`StructuredOutputValidationError` carries the provider name, the requested `output_model`, the `StructuredOutputStrategy` that was used, the underlying validation error, and the raw provider response when available:

```python
from reusable_llm_provider.providers import (
    LLMGenerationError,
    StructuredOutputValidationError,
)

try:
    town = provider.invoke_structured(prompt, output_model=Town)
except StructuredOutputValidationError as exc:
    print(f"{exc.provider} produced unparseable output for {exc.output_model.__name__}")
    print(f"  strategy: {exc.strategy.value}")
    print(f"  validation error: {exc.validation_error}")
    print(f"  raw response: {exc.raw!r}")
except LLMGenerationError as exc:
    print(f"Provider {exc.provider} failed: {exc.original_error}")
```

## Default Models

The factory functions use sensible default models when none is specified:

| Provider  | Default Model                  |
|-----------|--------------------------------|
| Anthropic | `claude-haiku-4-5-20251001`    |
| OpenAI    | `gpt-5.4-nano`                 |
| Vertex AI | `gemini-2.5-flash`             |
| Ollama    | `gemma2`                       |

Any model may be specified explicitly via the `model` parameter to either the factory or the `LLMConfig` constructor.

## Versioning

This package follows [semantic versioning](https://semver.org), with one
reading made explicit: the **major** version changes only for something radical
that amounts to a new product. A **minor** release signals a breaking change,
before and after 1.0, and a **patch** covers everything else. Releases are git
tags `vX.Y.Z`. Pin the tag you depend on, as in [Installation](#installation).

### What counts as breaking

The test is whether something you were doing stops working. Not whether
anything is new, and not how big the change is. The contract covers the
[public contract](#public-contract) and its entry points (`LLMConfig`,
`create_provider`, `invoke`, `invoke_structured`, and the errors they raise),
**and the extras**.

**Not breaking** (a patch):

- a new function, class, constant or error type;
- a new method, or a new optional parameter or configuration field;
- a new backend behind a new extra;
- a new default model, or a raised minimum version of a vendor SDK, unless it
  breaks something callers do (see below);
- a bug fix, even one that changes behaviour that was never documented, or
  makes the code do what its documentation already said.

**Breaking** (a minor):

- removing a function, or removing, renaming or reordering its parameters,
  and the same for what a call returns or raises;
- removing or renaming an extra, or removing something an extra installs. This
  breaks installs rather than imports, so it is easy to miss;
- requiring a credential, environment variable or configuration field that was
  not required before;
- a new default model, or a new minimum SDK version, whose API no longer
  accepts something callers could pass before, such as a model that rejects
  `temperature`;
- dropping support for a Python version.

Each extra is tested on its own in CI, and the built wheel is tested bare, so a
change to the extras is caught before release.

### How releases are made

- **A release takes the highest level its contents need.** Several additions
  that break nothing are one patch.
- **Breaking changes are batched** into one minor release rather than one
  each, so you are asked to adapt as rarely as possible.
- **Deprecate before removing where possible.** A deprecation warning breaks
  nothing, so it ships in a patch; the removal comes in a later minor.
- **The version is changed when a release is cut, not in each pull request.**
  It lives only in `pyproject.toml`. Contributors should leave it alone.
- **A minor release says what to change.** Its release note, in
  `docs/releases/vX.Y.0.md`, tells you what you must do differently, and this
  README is updated in the same release. A patch has no release note.
- **Published tags never move.** A release that was numbered wrongly stays as
  it shipped, and the next one is judged right.

## Development

This project uses Poetry for dependency management.

### Environment Setup

```bash
poetry install --all-extras --with dev
```

The extras are needed for development even though they are optional for
consumers: the unit suite patches vendor symbols such as `anthropic.Anthropic`,
and the functional tests call the real SDKs.

### Commands

| Command                  | Description                                                        |
|--------------------------|--------------------------------------------------------------------|
| `make test`              | Run the unit test suite.                                           |
| `make test-functional`   | Run live tests against real LLM providers.                         |
| `make format`            | Apply safe lint fixes, then format with Ruff.                      |
| `make format-check`      | Verify formatting without rewriting anything (what CI runs).       |
| `make lint`              | Run Ruff lint checks.                                              |
| `make check`             | `format-check`, `lint`, `test`. Does not modify files.             |
| `make coverage`          | Run tests with coverage enforcement.                               |
| `make coverage-html`     | Create an HTML coverage report.                                    |
| `make import-boundaries` | Verify each optional dependency is imported by one module.         |
| `make check-extras`      | Verify a backend is usable iff its extra is installed.             |
| `make deps-check`        | Verify imports are declared, and declared in the right group.      |
| `make deadcode`          | Report unused code. Advisory; not part of `check`.                 |
| `make test-wheel`        | Run the shipped tests against a built and installed wheel.         |

### Import Conventions

Imports go at the top of the module. There are two deliberate exceptions, both
of them inside a function body:

- **Optional dependencies**, guarded so the absence is actionable. Each provider
  imports its vendor SDK inside `__init__`, wrapped in `_requires_extra(...)`,
  which turns a bare `ModuleNotFoundError` into a `MissingBackendError` naming
  the extra to install. This is what lets `providers.py` define all four
  provider classes with no backend installed.
- **Expensive imports**, deferred when they cost more than roughly 100 ms and
  are not needed on every path. Measure before deferring:

  ```bash
  python -X importtime -c "import reusable_llm_provider.providers"
  ```

  The vendor SDKs cost about 1.03 s of the 1.09 s this module used to take,
  which is what motivated the extras.

Each optional dependency must also be imported by **at most one** library
module, which owns it and hands out instances; everything else receives an
implementation by injection. `make import-boundaries` enforces this. Today every
vendor SDK is imported only by `providers.py`.

Ruff's `PLC0415` (imports inside functions) is intentionally **not** enabled: a
linter cannot distinguish a deliberate deferred import from an accidental one,
so enforcing it would mean a `noqa` on every guarded import. `scripts/check_extras.py`
enforces the part that actually matters — that no vendor SDK is imported at module
scope — and CI runs it in environments built with one extra, and with none.

### Testing the Built Package

`make test-wheel` builds a wheel, installs it into a throwaway virtualenv, and
runs the **shipped** tests against the installed package from a different
working directory. The directory change is the point: from the repository root
`import reusable_llm_provider` resolves to the source tree even when the wheel
is installed, so a test run there would silently exercise the wrong code.

It catches what a source-tree run cannot — a file that does not ship, or a test
that depends on the repository. Two tests are skipped under it by design: one
asserts the repository layout, and one reads `pyproject.toml`, which is not part
of a wheel.

The wheel is installed **bare**, with no extras, because that is the supported
install. Tests marked `needs_backends` — everything in `test_providers.py`, which
patches vendor symbols or constructs providers — are deselected, and
`test_packaging.py` covers what must hold with no backend at all: the package
imports, all four providers are defined, and an absent backend raises
`MissingBackendError` naming its extra. Those last assertions can only run
somewhere the backends are genuinely missing, so they skip in development and
execute here.

Installing `[all]` instead would also work, but it downloads every vendor SDK on
every CI job — 136 MB against 35 MB — and grows with each backend added.

### Dead Code and Dependency Hygiene

`make deps-check` (deptry) verifies that every imported package is declared, and
declared in the right group. It is part of CI and its failures are usually real.

`make deadcode` (vulture) is **advisory** and is deliberately not part of `make
check` or CI. A library's public API is uncalled by construction, so the report
needs reading rather than obeying — `LLMProvider`, `LLMTransportError` and the
unused `StructuredOutputStrategy` members are all deliberately present. Those
known findings are baselined in `deadcode-whitelist.py`, so the target reports
only *newly* dead code. Regenerate the baseline with:

```bash
poetry run vulture --make-whitelist reusable_llm_provider scripts > deadcode-whitelist.py
```

### Functional Tests

Functional tests under `functional_tests/` make live calls to real LLM providers and are excluded from the default `make test` target and from CI. Run them locally with:

```bash
make test-functional
```

Requirements:

- A `.env` file at `secrets/.env` containing the API keys for the providers being exercised. `load_reusable_llm_provider_env()` (called from `functional_tests/conftest.py`) loads this file at collection time. Recognized keys include `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENAI_ORGANIZATION`, `VERTEX_PROJECT_ID`, and `VERTEX_LOCATION`.
- For Vertex AI, a valid `gcloud` authentication (`gcloud auth application-default login`).
- For the Ollama tests, a running local Ollama server with the default model pulled (`ollama pull gemma2`).

The `secrets/` directory is gitignored apart from its README; the `.env` file never leaves your machine. Tests for providers whose credentials are absent will fail fast rather than skip — this is intentional, so that a partial configuration is visible rather than silently ignored.

## Project Structure

```
reusable-llm-provider/
    reusable_llm_provider/
        __init__.py
        _version.py
        config.py              # LLMConfig and factory functions
        providers.py           # Provider implementations and create_provider
        py.typed               # Ships the annotations to consumers
        tests/
            test_config.py
            test_packaging.py  # What must hold for an install with no backend
            test_providers.py
            test_version.py
    functional_tests/          # Live calls to real providers; not run by `make test`
        env.py                 # Loads secrets/.env for the live tests only
    scripts/
        check_extras.py        # Asserts backends are installed iff their extra is
        import_boundaries.py   # Asserts each optional dependency has one owner
    deadcode-whitelist.py      # Vulture baseline; see Dead Code below
    docs/
        releases/              # A release note for each minor; see Versioning
    pyproject.toml
    README.md
```

## Design Notes

- **Public contract is Pydantic-typed, not JSON.** The caller supplies a model class and receives a validated instance. JSON Schema may be derived internally from the model when a backend requires it, but is not part of the public surface.
- **Local validation is mandatory.** Even when a strategy claims native schema enforcement, the candidate value is always re-validated against `output_model` before being returned. The shim's contract is grounded in local type safety, not vendor promises.
- **Strategies are interchangeable internal details.** Different providers may use different mechanisms to produce structured output: native JSON-schema decoding, tool calling, constrained decoding, text extraction, or framework mediation. These are modeled by `StructuredOutputStrategy` so maintainers can reason about and swap them as provider ecosystems evolve. Today every provider uses the `LANGCHAIN_MEDIATED` strategy via `with_structured_output`; a future migration to native paths will not change the public contract.
- **No framework leakage.** LangChain, when used internally, is treated as one possible adapter. Its result shapes (`{"parsed", "raw", "parsing_error"}`, parser objects, method-specific naming) do not appear in the public interface.
- **Protocol-based interface.** `LLMProvider` is a `typing.Protocol`, so adapters to additional backends do not need to inherit from a shared class.
- **No implicit global state.** The package does not read environment variables, configuration files, or secret stores of its own accord.
- **Neutral vocabulary over passthrough.** Where a control diverges across providers — `temperature`, `thinking` — the public parameter is provider-neutral and each provider maps it. A passthrough would push per-provider branching into every caller, which is the thing this library exists to prevent.
- **Unset means absent, not null.** Optional controls default to `None` and are omitted from the request entirely. Several providers reject parameters their newer models no longer support, so sending a default value makes those models unusable.
- **Backends are optional, and absence is actionable.** Vendor SDKs are extras rather than hard dependencies, imported inside the constructor that needs them. A consumer of one backend does not install, or wait for, the other three. The cost of that choice is that a missing backend fails at construction rather than at import, so the failure names the extra to install and chains the original `ModuleNotFoundError` as its cause.
- **Nothing ships that a consumer cannot use.** The package holds no path helpers, data directory or environment loading, because every one of those addresses the repository rather than the installed package: from a wheel they resolve inside `site-packages` and mean nothing. Repository-addressing code lives with the tests that need it.
- **The LangChain model is built on first use.** Only `invoke_structured` needs it, so a caller that only generates free-form text never constructs one, and never inherits its failure modes. Each provider's native client stays eager, so a missing extra is still reported by `create_provider` rather than at the first structured call.
- **Thin wrapper.** The abstraction is intentionally minimal. It unifies construction and invocation, but does not attempt to normalize provider-specific features such as streaming or multimodal inputs.
