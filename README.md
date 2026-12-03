# The Module 8 support application

Module 7's support service, with retrieval over a policy library and a structured final answer; then, one jump at a
time, checks on that answer, bounds on every request and a run record of each one. This folder is one stage of it:
your project (`support_app_starter/`, **My project** in VS Code), an instructor checkpoint, or the reference solution
(`support_app_solution/`, the application every demo drives). Setup is shared: see `PRECLASS_SETUP.md` at the package
root.

## Layout

| File | Responsibility | Arrives | Session 1 |
|---|---|---|---|
| `data/policies/` | 13 policy documents of a fictional company, Tidewell Software | start | §2 |
| `app/retrieval.py` | Split the policies into sections and search them with BM25 (`search_policy`) | start | §2 |
| `app/schemas.py` | Contracts: requests, responses, errors, and `SupportAnswer`, the model's final answer | start | §2; Exercise 1, task 3 |
| `app/evidence.py` | What the tools did in one turn, read from the conversation | start | §2, §3 |
| `app/service.py` | `SupportService`: runs the agent and turns its answer into the client's response | start; grows at each jump | §2 to §7 |
| `app/agent.py` | The model, the agent and its middleware, in order | start; grows at each jump | §2, §5, §6; Exercise 1, task 1 |
| `app/tools.py` | Demo support data and the tools, read-only or write | start | §2, §6; Exercise 1, task 2 |
| `app/validation.py` | Business rules: check an answer against the turn's evidence | §3 jump | §3 |
| `app/faults.py` | Make a tool fail on purpose, for tests, demos and evaluation cases | §3 jump | §4 |
| `app/limits.py` | The request deadline (the model-call limit is LangChain's) | §5 jump | §5 |
| `app/recording.py` | Run records: one JSON line per request | §7 jump | §7 |
| `app/settings.py`, `app/offline_model.py` | Configuration from `.env`; the offline demo model (rules, not AI) | start | Setup |
| `app/main.py`, `app/errors.py` | The FastAPI adapter and the error table, from Module 7 | start | |
| `tests/` | Unit and end-to-end tests with a scripted model; no key, no network | each jump brings its own | §3 to §7; Exercise 1 |
| `scripts/chat_cli.py` | Ask the application a question from a terminal | start | §2 |
| `scripts/show_run.py`, `scripts/revalidate.py` | Read a run record; re-check stored answers with today's rules | §7 jump | §7; Exercise 1, task 3 |
| `evals/` | Evaluation cases, checks and the runner | session 2 | |

## Commands (from this folder)

```text
python -m pytest -q                            # no key, no network
python -m scripts.chat_cli                     # ask a question; an empty line quits
python -m scripts.show_run --last              # from the §7 jump on: the run record of your last request
python -m scripts.show_run 85ec231a --folder ../recordings   # a recorded gpt-5-mini run
python -m uvicorn app.main:app --reload        # the API, as in Module 7: http://127.0.0.1:8000/docs
```

`python ../recover_checkpoint.py` lists the stages, and what `pytest` reports at each. From the §7 jump on, every
request you make writes a record into `runs/`; the records hold no keys, and emails are redacted before anything is
stored.
