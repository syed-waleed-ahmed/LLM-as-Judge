# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.10.2] - 2027-01-02

### Changed

- The default judge model's agreement with people is now measured on 200 MT-Bench pairs (364
  votes) instead of 30. It agrees with 66.2% of the votes (95% interval 59.9% to 72.0%), about as
  often as two people agree with each other (65.8%) and as GPT-4 does (67.0%). The
  [benchmarks](docs/project/benchmarks.md#agreement-with-people-mt-bench) have the details, and
  `benchmarks/mtbench/` has every verdict. The 30 verdicts of the pilot on Groq are in
  `gpt-oss-120b-groq.csv`.
- The documentation is rewritten. The README is a short introduction, and the details are in guides
  under `docs/`, which read the same on GitHub and on the
  [documentation site](https://syed-waleed-ahmed.github.io/LLM-as-Judge/). New guides cover
  evaluations, validating the judge, the dashboard and the REST API, and the deployment page covers
  Docker. Tests check that every setting is documented with its default and that links between the
  documents work.

## [2.10.1] - 2026-12-31

### Fixed

- A dataset run that was cut off exactly between a row and its line break lost that row at the
  next start. The resume counted the row as judged and removed its line from the checkpoint. A
  job of the REST API then showed one row fewer than it counted after a second restart, and the
  CLI judged the row again. The line now stays.
- A `DatasetRunner` that had stopped itself, on a spent call budget, the provider's daily quota
  or Ctrl+C, judged nothing when `run()` was called again. It starts afresh now. A stop that
  the caller asked for through `stop_event` still holds.
- On Linux and macOS, "Record this run" in the dashboard removed the checkpoint also while
  another session was judging the same rows again, and that run went on without one. The file
  now stays while a run writes to it.
- A job of the REST API that was being cancelled when the server was killed came back with a
  count of judged rows below the rows it showed. It counts the rows it has.
- A call that a provider refused with "try again later" only after the window of a call budget
  had ended was given back to the next window, which then allowed one call too many.
- `LOG_FORMAT` with any value but `text` or `json` stopped every command with "invalid
  settings", also `JSON` in capitals and an empty value. The name has no prefix, so it can be
  in the environment for another program, and before 2.7.0 it was not read at all. Now `json`
  in any case is the JSON format, and every other value is the text format.
- The OpenAPI document and `Criterion.model_json_schema(mode="serialization")` have described
  a criterion as an object without fields since 2.7.0. They name its fields again.
- `confidence_interval(deltas=...)` and `self_preference_warnings(judge_model=...)` have raised
  a `TypeError` since 2.7.0, which renamed the two parameters to `values` and `judge_models`.
  The old names work again.
- `llm_judge.api.jobs` was missing after `import llm_judge.api` alone, although the notes of
  2.7.0 say that the old import path still works. It is there again.
- The notes of 2.7.0 did not say that `schema_version` in results went from "1.3" to "1.4".
  They say so now.
- SECURITY.md said that the cap on concurrent evaluations answers 503 for jobs too. It limits
  the workers of a job, and a full job queue answers 429.

## [2.10.0] - 2026-12-31

A release of security fixes, from a review of the server and of every path that takes content from
outside. A login in the address of a judge is no longer shown anywhere, the text log and the
terminal spell control characters out, the public demo keeps tracebacks and addresses to itself,
and inputs that kept a server busy have limits.

Before you upgrade:

- A YAML dataset holds at most 100,000 values, about 9,000 rows of five columns. Save a larger
  one as CSV or JSON Lines.
- The `experiment` and `run_name` of a job take at most 200 characters, and an agent trace has
  limits on its tools and names. The Changed entries below have the numbers.
- If the base URL of your judge holds a login, the rows of a checkpoint are judged again when
  it is resumed.

### Security

- A login in the address of a judge was shown. `JUDGE_OLLAMA_BASE_URL`, `JUDGE_OPENAI_BASE_URL`
  and `JUDGE_EMBEDDINGS_BASE_URL` can be written as `https://user:password@host/v1`, for a
  server behind HTTP basic authentication. The whole address, password included, was part of
  `GET /api/v1/providers` and `GET /api/v1/system/status`, of 502 and 503 replies, of the error
  of a row, which a recorded run keeps, of the dashboard's Settings page and of the `Settings`
  repr. The login is now taken out of the address when the provider is built and sent as a
  header, so no reply, log line or stored run has it.
- A text of a request could write lines into the text log. A row id with a line break started
  a new line there, which could be made to look like an entry of its own. A line of the text
  log now shows control characters spelled out, as `\n` or `\x1b`, and the lines of a
  traceback are indented under their entry. JSON logs were not affected.
- The public demo showed a traceback and the addresses of its judges. In demo mode an
  unexpected error on a page came with its traceback, which names folders of the server. The
  page now says that it failed, and the traceback goes to the log. The Settings page showed
  the base URLs of the judges, also inside the answer of a health check, where the address of
  a hosted model can hold an account id. In demo mode it leaves the addresses out. Outside
  demo mode both are as before.
- Control characters of a dataset reached the terminal. `llm-judge datasets validate` and the
  other commands print ids, column names and messages as they are, so an escape sequence in a
  file from somebody else could clear the screen or set the title of the window. On a terminal
  these characters are now spelled out, as `\x1b`. Output that goes to a file or to another
  program is unchanged, and so is `llm-judge serve`, whose web server colours its own lines.
- A formula behind `;` or a tab could hide behind double quotes in an exported CSV file. The
  cell `m;"=1+1;z` is written with its quotes doubled, which a spreadsheet set to `;` as the
  separator reads as an empty quoted text and then the formula. It gets the single quote now.
- Small inputs could keep a server busy for seconds or minutes:
    - A dataset of 40,000 columns took 13 seconds to check and one of 40,000 rows with repeated
      ids took 9. They take under a second now.
    - A YAML dataset of 200 kB took 5 seconds and 69 MB to read, and nothing but the size of the
      file limited it. A YAML dataset now holds at most 100,000 values, and validating one
      through the REST API counts as a running evaluation.
    - An agent trace of 12 kB made 1 MB of messages, each naming every missing argument. The
      lists and names of a trace have limits now, and a message names five arguments at most.
      The dashboard draws the first 50 checks of a trace, and in demo mode its trace box takes
      ten times the demo's input limit.
    - A judge's reply in a code fence that was filled with spaces took 19 seconds to read at
      100 kB. It takes milliseconds now.
    - A job could be given an experiment or run name of any length, which every list of runs
      then returned. Both take 200 characters at most.

### Changed

- A YAML dataset holds at most 100,000 values (keys, cells and list items), which is about
  9,000 rows of five columns. A larger one is refused with a message that says to save it as
  CSV or JSON Lines.
- `experiment` and `run_name` of `POST /api/v1/jobs` and of a benchmark job take at most 200
  characters. A longer one is a 422.
- An agent trace takes at most 1,000 tools and 1,000 expected tools, 100 required arguments
  for a tool, and names of 200 characters.
- Rows that were judged through an address with a login are judged again when their
  checkpoint is resumed, because the address is part of what a checkpoint is checked against.

### Fixed

- A server with `JUDGE_API_JOBS_DIR` did not start when a job file held a date it could not
  read. Such a job is now left out and named in the log. At its start the server also deleted
  every `.jsonl` file of that folder that belonged to no job, also one that was never its own.
  It now deletes only files that are named like a job's. Among them is the unfinished copy of
  a job that a killed server left behind, which held the texts to judge and used to stay.
- `Retry-After: inf` from a judge's server ended in a 500 from the REST API. A wait that is
  no finite number is now ignored, and one that the error message names is still read.
- `POST /api/v1/jobs` with a row nested hundreds of levels deep answered 500. It answers 422.
- A YAML dataset with a number of thousands of digits ended in a bare `ValueError`. It is a
  dataset error now, which the CLI and the REST API report like any other.

## [2.9.1] - 2026-12-31

### Security

- An error of the REST API could name a file or the database of the server. `GET
  /api/v1/jobs/{id}/rows` answered 422 with the path of the job's file when that file was
  damaged, as if the request were wrong. It answers 500 `job_rows_unreadable` now. A PostgreSQL
  store that could not be reached was named with its user, host and database, though never with
  its password, in the 503 `store_unavailable` reply and in the error of a job whose run could
  not be recorded. In all three places the reason goes to the server's log now, and the client
  reads only what could not be done.
- A job that an unexpected error ended showed the text of that error, which can name a file of
  the machine, as in `[Errno 13] Permission denied: '/srv/...'`. It now says that an unexpected
  error ended it, and the log has the text. An error of the library itself, such as a provider
  that can't be reached or a dataset that is wrong, is shown as before. The same holds for a
  dataset run in the dashboard.

## [2.9.0] - 2026-12-30

A small release of fixes for the REST API and for `validate`. `llm-judge serve` no longer believes
a forwarded address from the machine it runs on, a job that stops after a restart shows the rows
it had judged, and the tie-margin table agrees with the report.

Before you upgrade:

- If a reverse proxy on the same machine fronts your API, set
  `JUDGE_API_TRUSTED_PROXIES=127.0.0.1`. The Security entry below says what happens without it.
- The `api` extra needs Uvicorn 0.31 or newer.

### Added

- `JUDGE_API_TRUSTED_PROXIES`: the addresses or networks of the reverse proxies in front of
  `llm-judge serve`. Behind them a request is rate limited by the visitor's address, not by
  the proxy's.

### Changed

- The `api` extra needs Uvicorn 0.31 or newer, the first that reads a network in its list of
  trusted proxies.

### Security

- `llm-judge serve` believed `X-Forwarded-For` from the machine it runs on, which is Uvicorn's
  default. A client on that machine could name another address in every request. Each address
  has a rate limit of its own, so the limit never reached that client, also not when it tried
  one wrong key after another. The header is now believed only from the proxies named in
  `JUDGE_API_TRUSTED_PROXIES`, and from nobody while that is empty. **If a reverse proxy on the
  same machine fronts your API, set `JUDGE_API_TRUSTED_PROXIES=127.0.0.1`.** Without it every
  visitor without a valid key has the proxy's address and shares one rate limit, and a redirect
  names `http` where the proxy serves `https`. Uvicorn's own `FORWARDED_ALLOW_IPS` is still used
  while the setting is empty.

### Fixed

- A job that a restarted server could not finish, because it has another judge or other
  settings than the server that began the job, showed none of the rows that were already judged
  and counted none as done. After one more restart it showed them and still counted none. A job
  that waits for the next start counted none either. Such a job now shows and counts its judged
  rows as soon as it stops.
- Two jobs that were queued within one tick of the clock, which is up to 16 ms on Windows,
  could continue in the other order after a restart. A later job now always has the higher
  number, also after the clock was set back.
- The tie-margin table of `validate` could give the run's own margin another agreement than the
  first line of the report. It decided every winner again from the stored scores, which keep
  four decimals, so a gap that was just above the margin counted as a tie. That row now has the
  verdicts of the run.

## [2.8.0] - 2026-12-30

A release of fixes. A second audit of the whole platform found results that were wrong, lost or
misleading in particular situations, and places where a key or a password could reach the wrong
server or an error message. The release also adds a setting for the reply length of
OpenAI-compatible servers and two warnings.

Before you upgrade:

- Settings are read only under their documented names, the ones in `.env.example`. A bare name
  that used to work, such as `OPENAI_API_KEY`, `TEMPERATURE` or `DB_PATH`, is no longer read:
  write `JUDGE_OPENAI_API_KEY`, `JUDGE_TEMPERATURE` or `JUDGE_DB_PATH`. `GROQ_API_KEY`,
  `GROQ_MODEL`, `LOG_LEVEL` and `LOG_FORMAT` are documented names and stay.
- `JUDGE_OPENAI_API_KEY` goes only to the server in `JUDGE_OPENAI_BASE_URL`. An embeddings
  endpoint on another host or port that needs the same key must be given it in
  `JUDGE_EMBEDDINGS_API_KEY`.
- A dataset file with capitalised field names, such as `Reference` or `ID`, is read with those
  columns now. It can get another kind and other ids than before, so its rows are judged again
  and don't pair up with those of an earlier run in a comparison.
- `--workers 0`, and `--no-checkpoint` together with `--resume` or `--checkpoint`, are usage
  errors. A command whose results went to a file beside the one asked for ends with exit code 1.
- Judge agreement between two runs counts only the rows that both runs judged word for word.

### Added

- `JUDGE_OPENAI_MAX_TOKENS` sets the longest reply of an OpenAI-compatible server. Without it some
  servers stop at 256 tokens, which is too short for most verdicts. The error for a reply that was
  cut off now names the setting.
- The warning `criterion_needs_reference`. `Correctness`, `Completeness` and `Factual
  Consistency` are criteria for grading against a reference, and their descriptions tell the
  judge to compare with the reference answer. Used by name in a comparison, a grade without a
  reference or a ranking, they asked for a comparison that the judge can't make, without a
  word. The result now says so, once for a ranking. Scores and prompts are unchanged, and a
  criterion with a description of your own is not flagged. The warning is about the criteria
  of a run, so it does not mark single rows as doubtful.

### Changed

- A column is recognised in any case: `ID`, `Reference`, `Output_A` and `Human_Score` are the
  fields `id`, `reference`, `output_a` and `human_score`. Until now only the aliases, such as
  `Question`, were read that way, and a capitalised field name was an ignored column: a file
  with `Question`, `Response` and `Reference` was judged without its reference. Such a file now
  gets the kind its columns say, and its own ids in place of row numbers, so the rows of an
  earlier run of it are judged again and don't pair up with the new ones in a comparison.

### Security

- The REST API asked for no key and counted no request when it was served below a path prefix:
  mounted in another application, or behind a proxy with `uvicorn --root-path /judge`. Every
  route answered anybody. The check now looks at the path below the prefix.
- Settings were also read from variables without the `JUDGE_` prefix, named after the setting:
  `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `TEMPERATURE`, `PROVIDER`, `DB_PATH` and the others, in
  the environment and in `.env`. An `OPENAI_API_KEY` that another tool uses was sent as the
  token to the server named in `JUDGE_OPENAI_BASE_URL`. Only the documented names are read now.
  If a setting stops working after the upgrade, give it its documented name.
- `JUDGE_OPENAI_API_KEY` was sent to the embeddings server when `JUDGE_EMBEDDINGS_BASE_URL`
  named another server and no `JUDGE_EMBEDDINGS_API_KEY` was set. The key now goes only to
  the scheme, host and port of `JUDGE_OPENAI_BASE_URL`. An embeddings endpoint elsewhere that
  needs the same key must be given it in `JUDGE_EMBEDDINGS_API_KEY`.
- A database URL that the store did not take for PostgreSQL was opened as a SQLite path, and
  the error repeated it with its password, also in the REST API's answer. That happened for
  `postgresql+psycopg://`, an upper-case scheme and a URL inside quotes or after a space.
  All of them are PostgreSQL URLs now. A connection in another form (`host=… password=…`,
  the URL of another database, `user:password@host` without a scheme) is refused with a
  message that repeats none of it; the first of these used to create a database file with
  the password in its name.
- A Markdown report took text from the dataset and from the judge's server for its own layout.
  A row id, a model name, a run or experiment name or the error page of a server could put an
  image that the reader's viewer fetches, a link, raw HTML or a heading and a table of its own
  into the report. Such text is now escaped and shown as it is, and a backtick in a server's
  fingerprint no longer ends its code span. Notes of several lines are quoted like the judge
  instructions; both remain the operator's own Markdown.
- A formula inside a cell of an exported CSV was left as it was when it followed a `;` or a
  tab, as in a model called `gpt;=1+1`. A spreadsheet that takes one of these for the
  separator, as Excel does in many countries, starts a cell there and works the formula out.
  It gets the leading `'` now, like a formula at the start of a cell.
- The dependency audit in CI installed the project with its `ui` extra only, so FastAPI,
  PyYAML and psycopg, which the Docker image and the `api`, `yaml` and `postgres` extras
  ship, were never checked for advisories. It now installs every extra of the image.
- An input made of blank lines kept the injection check busy for up to a minute at the default
  input limit, and every other request of the server or the dashboard waited meanwhile. The
  check now takes a few milliseconds for any input.

### Fixed

- Small models on Ollama failed at reference grading and RAG evaluation. They could repeat the same
  criteria until the context window was full, which took minutes and ended in an error or a timeout,
  or leave out passages. The reply schema now asks for as many entries as the checks expect. With
  `qwen2.5:1.5b`, the replies accepted without a repair went from 12 to 36 of 36 for reference
  grading and from 0 to 15 of 18 for RAG. The error for an endless reply also says that a larger
  window doesn't help there.
- The dashboard mixed up two runs of the same name recorded in the same minute. The lists showed
  the same label for both, and every click exchanged the newer run for the older one without a
  word: on the Review page the row changed under the reviewer and the answer was lost, and
  Compare runs, Analytics and Judge agreement could show the figures of the other run. The newer
  one now carries the end of its id. Judge agreement could already do this in 2.6.4, for any two
  runs of the same name and judge.
- With `JUDGE_FALLBACK_PROVIDERS` set and the fallback down, a rate limit of the primary judge
  failed the row at once instead of being waited out, and a used-up daily quota failed every
  remaining row instead of interrupting the run for `--resume`. The error of the last provider
  alone decided. A chain is now tried again if any of its providers can be, after the shortest
  wait one of them asked for.
- An explanation that quotes `<think>` or `</think>`, as when an output leaks such a tag, cut the
  judge's reply at that place unless the reply was one bare JSON object. The reply was refused
  and asked for again, or the draft that came before a correction was taken for the verdict.
  A tag inside the answer is now read as the text it is.
- A reply with half an emoji in it, which a model writes when it stops inside one or escapes one
  half, was accepted, and then the run could not be recorded: every judged row was lost on that
  one character, and an empty experiment stayed behind. The half is now replaced by U+FFFD when
  the reply is read.
- The same half character in a text to judge, which a program that cuts a text inside an emoji
  sends, was answered 500 by most REST routes, refused as "not a valid string" in a dataset
  row, and ended a direct call with a `UnicodeEncodeError`. It is read as U+FFFD everywhere,
  the way browsers read it, and the text is judged.
- A reply that was cut off inside deep nesting, as when a small model repeats a bracket until
  its window is full, ended the evaluation with a `RecursionError` from the Ollama and
  OpenAI-compatible providers. It is now the cut-off reply it is, and the judge asks again.
- A response that could not be decoded, a loop of redirects or a `usage` field that is no object
  ended the evaluation with an error of httpx or of Python instead of a `ProviderError`. Token
  counts that a server reports as `true`, `false` or below zero are no longer added up.
- `llm-judge health` ended in a traceback, and `/api/v1/system/status` answered 500, when a
  server listed its models as `null` or the health check of a plugin raised. A check that fails
  is now a failed check.
- A job that a restarted server could not continue, say because its provider key was missing,
  was shown as failed, and deleting it changed nothing: the next server judged its rows and
  recorded the run. Deleting it now cancels it for good. Its error says that it is tried again
  at the next start, and the rows it had judged can be read meanwhile.
- `scripts/mtbench_study.py order` went on after Ctrl+C: the way of asking that was interrupted
  stopped, the other one judged every remaining pair, and the command ended with exit code 0.
  It now stops both, says so and ends with 130; repeating the command goes on from there.
- `batch`, `validate`, `stress` and `benchmark` first tried their output file when every row was
  judged. A file that could not be written, such as one open in a spreadsheet on Windows, ended
  the command with "Permission denied", and a run without a checkpoint lost its rows. The file
  is now tried before the first row. If another program takes it during the run, the results
  go to a file beside it, `results.rescued.csv` for `results.csv`, and the command says so and
  ends with exit code 1.
- `llm_judge.batch.read_records` took the id `0` of a JSONL row for a missing one and gave the
  row its row number, which another row could have: two results then carried the same id. A row
  without an id whose row number is the id of another row is refused now.
- With a result cache (`JUDGE_CACHE_SIZE`), one failed call to the embeddings server was kept:
  the result without its semantic similarity was served for the same answer until the cache
  dropped it, also when the server worked again. Such a result is no longer cached.
- An embeddings server that returns a vector with a value that is no number gave a semantic
  similarity of 1.0, the highest there is, without a warning. It is now reported as
  `semantic_similarity_unavailable`, and `cosine_similarity` raises for such a vector.
- A SQLite store whose file can only be read, as on a read-only mount, no longer opened since
  2.7.0: "attempt to write a readonly database". It opens again, and its runs can be read,
  compared and exported. Recording into it is refused as before.
- With both orders judged, the explanations of the swapped order are rewritten to the labels
  of the result. That missed a letter on its own in several common turns: "A didn't answer",
  "A provided less detail", "Hence B wins", "the winner is B", "edges out A", and a single
  "but B offers more". The explanation then argued against its own verdict. These are read as
  outputs now, and the options of a task, as in "options A, B and C", are no longer exchanged.
- An agent trace with a long list of tools lost its steps and its final answer at the input
  limit, and the check said "the final answer was kept": the judge graded a list of tools. The
  answer and the steps now come first, and tools from the end of the list are left out, with
  a note for the judge. When the answer alone is longer than the limit, the check says that
  its end was cut off. A trace without steps no longer reports one step as left out.
- `BatchEvaluator.run` went on after Ctrl+C until every row was judged, and only then let the
  interrupt through: the calls were spent and no result came back. The rows that still wait
  are no longer judged.
- A round robin gave two candidates with the same win rate and the same mean score different
  ranks when their scores were rounded in different ways: 0.7778 and 0.3333 average 0.55555,
  twice 0.5556 average 0.5556, and both are 5/9. Mean scores that differ by less than the last
  decimal of a score share a rank now.
- The rank correlation between a judge and people did not count two rows with the same mean
  human score as tied when the means came from different votes: 0.1, 0.2 and 0.3 average 0.2
  less the last bit of a float. With several human scores per row the figure was off, mostly
  in the third decimal and by more in a small sample. Equal means are ties now.
- With a handful of rows, `validate` on a graded dataset gave intervals that leave the scale:
  a mean distance of "0.250 | 0.000 to 3.426" between scores from 0 to 1, or a judge that is
  between 4.8 below and 5.4 above people. The intervals of the mean distance, of judge minus
  people and of the distance between people now end where the scale ends.
- `measure_human_agreement` and `measure_score_agreement` could give a kappa outside its own
  interval when they were called with a handful of `resamples`. The interval now holds it.
- Judge agreement between two runs paired rows by id and task alone. Two runs over other
  outputs, such as two versions of a model, were reported as the agreement of two judges, or
  as "run-to-run stability" of one. Only rows that both runs judged word for word are paired
  now, and a note counts the rows that were left out.
- A criterion of a graded run that is named like a column of the results (`id`, `model`,
  `error`, `feedback`, `overall_score` and the others) was written over that column: in the
  CSV and in the rows of a recorded run every id read `5.0`. Its scores now go to a column of
  their own, `id (score)`.
- `POST /api/v1/datasets/validate` with CSV `content` changed a line break inside a cell from
  `\r\n` to `\r\r\n` on a server that runs on Windows, so the dataset got another
  fingerprint than the same file has on disk. The content is read as it was sent.
- Analytics, Time and tokens: the chart numbered only the runs that have a time per verdict,
  and the table every run, so run 2 of the chart was run 3 of the table as soon as one run
  came from the cache or failed. The table now carries the chart's numbers, and a run that
  is not on the chart has none.
- Analytics, Scores: the histogram of pairwise margins put the same lead into different bars
  for the two outputs (A ahead by 0.5 in "0.5 to 0.6", B ahead by 0.5 in "0.4 to 0.5"), and
  an exact tie into the bar "A ahead by 0.0 to 0.1", in A's colour when the tie margin is 0.
  The bars are centred on 0, 0.1, 0.2 and so on now, alike on both sides, and a tie has the
  neutral bar in the middle.
- `--workers -1` ended `rank`, `batch` and the other commands in a traceback from the thread
  pool, and `--workers 0` ran with the default number without saying so. The option takes a
  whole number from 1 up, like `--max-calls`, and anything else is a usage error.
- `--no-checkpoint` together with `--resume`, or with `--checkpoint`, was taken without a word:
  the run kept no checkpoint and judged every row again. Both pairs are a usage error now,
  before any row is read.
- `validate --pass-threshold` with `--limit` or `--sample` could choose rows of which none has a
  human label. It judged them and then asked for a `human_score` column that the file already
  has. It stops before the first call now and says that the chosen rows have no label.
- A checkpoint with a line of another shape (a number, a list, an object without `id`,
  `fingerprint` or `ok`) ended `--resume` in a traceback, a judged row without its result
  counted as judged, and a result that no longer fits the result model ended in a validation
  error. The first two are reported as a corrupt line with its number, like a line that is
  not JSON, and the last one names the checkpoint and the row.
- An empty run id was read as the prefix of every run. With one run in the store,
  `llm-judge experiments delete ""`, for example from a script with an empty variable,
  deleted it. An empty id now matches no run.
- `llm-judge serve` ended in a `KeyError` from Uvicorn when `LOG_LEVEL` or `--log-level` was
  `WARN`, `FATAL` or a name that is no level, although every other command takes them. The
  server now gets the level as the number that logging gives the name, and INFO for a name
  that is no level, as the other commands do. Uvicorn's own `trace` still works.
- `llm-judge serve --host 0.0.0.0` printed no warning when `JUDGE_API_KEYS` held only blanks
  or commas, although such a value leaves the API open. The warning now looks at the keys the
  API reads from the setting.
- A job, or a `batch`, `validate` or `benchmark` run, with an experiment name made of blanks
  was judged first and failed afterwards, when the run was to be recorded: "Experiment names
  must be non-empty". The API answers 422 and the commands end with a usage error before the
  first call. An empty name still means that the run is not recorded.
- The REST API answered 500 to any request with a header value that is not UTF-8, such as a
  `User-Agent` or `Referer` that a client sent as Latin-1. The size limit read every header
  as UTF-8 to find `Content-Length`. It reads that one header now, as bytes.
- A request that ended in an unexpected error left no request line in the JSON log, its
  traceback line had no `request_id`, so it could not be found by the id in the answer, and
  the 500 answer had no CORS header, so a browser showed a network error in its place. The
  error is now answered inside the request context: one `request` line with status 500, the
  traceback under the same id, and the same headers as any other answer.
- Dashboard: with `JUDGE_MAX_CRITERIA=1` the Playground and Datasets pages ended in an error,
  because their own choice of two criteria was more than the picker takes. So did any page
  that got more criteria from a judge profile than the server's limit. The picker now keeps
  the first criteria up to the limit and says so when it leaves some out.
- Review page: a row of the random sample that somebody answered again after seeing the
  judge's answer was named in two notes under the agreement, as left out of the sample and
  as a reviewed row outside it. Only rows that are not in the sample count as outside it
  now (`ReviewedRows.outside`).
- Analytics, Time and tokens: "Why rows failed" added up the failures of each run by cause,
  but not over the runs, so the same rate limit with another waiting time was one line per
  run. The causes are added up over all runs shown.
- Ranking: `candidate_models` had to name a candidate by its id after trimming, as text, while
  the candidates themselves may be given with blanks around an id or with a number. A model
  given under ` x ` or `1`, spelled as the candidate is, was refused as an unknown candidate.
  Both are read the same way now, and a model given twice for one candidate is refused.
- Panel: a member that raises the same error object on every call had its name put in front
  of the message again each time ("lab:flaky: lab:flaky: down"). It is named once.
- RAG evaluation with a reference: when the judge left the statements of the reference out
  of its reply, context recall was missing from the result without a word. The result now
  carries the warning `no_reference_statements`.
- Ranking: a candidate longer than `JUDGE_MAX_INPUT_CHARS` is cut for the judge, but the
  warning `input_truncated` was only on the single matches or grades. The leaderboard, the
  text of `llm-judge rank` and the top of the JSON result never said that the judge had seen
  part of a candidate. The ranking now names each cut text once among its own warnings.
- The REST API answered 400 with the server's file path when its store could not be opened, as
  if the request were wrong. It answers 503 `store_unavailable` now, and the reason goes to the
  server's log.
- A blank `JUDGE_DB_PATH` opened a private SQLite database that was gone when the program
  closed, with every run recorded in it. A blank value now means the default file, and the store
  refuses an empty location.

## [2.7.0] - 2026-12-28

A judge can now be measured against people in every scoring mode. Each recorded verdict can be
opened, read and reviewed in the dashboard, and each result says which judge gave it and what it
used.

Before you upgrade:

- The experiment database is upgraded when it is first opened, and older versions of the library
  then refuse it. A SQLite file is copied to `<file>.v1.bak` first; back up a PostgreSQL database
  yourself.
- The dashboard needs Streamlit 1.56 or newer.
- Replies are held to a JSON schema where the server supports it. `JUDGE_STRICT_JSON=false`
  brings back the plain JSON mode.

### Added

- Two warnings. `identical_outputs`: both outputs are the same text, yet one won.
  `claim_without_evidence`: the RAG judge called a claim supported without naming a passage.
  Like every warning, they leave the scores alone.
- `Judge.with_settings(tie_margin=0.1)` gives a copy of a judge with other judging settings. The
  copy shares the provider, the cache and any rate-limit pause in force.
- `JUDGE_OLLAMA_NUM_CTX` sets the context window of a local model, in tokens.
- `ReplyCutOffError`, a `ResponseParsingError` for a judge's reply that hit a length limit.
- `StoreUnavailableError`, an `ExperimentError` for a database that can't be used right now. The
  API answers it with 503 `store_unavailable` and a `Retry-After` header.
- `ExperimentStore.get_rows` takes `limit` and `offset`, and `count_rows` counts a run's rows.
- `RequestProvider`, a base class for providers that report more than the judge's text: the
  tokens, why the reply ended and the server's model fingerprint (`JudgeRequest` in,
  `JudgeReply` out). Providers that only implement `complete_json` work as before.
- Results say what they used: `metadata.usage` counts the judge calls, repair retries and both
  orders included, and their tokens. Rankings and dataset runs add up their parts, and the CLI and
  the run report show it. With your own prices in `JUDGE_PRICES`, they also show the cost.
- Replies are held to a JSON schema where the server and the model support it: Groq's default
  model, Ollama and most OpenAI-compatible servers, including LM Studio, which has no plain JSON
  mode. A server that refuses the schema is asked in JSON mode from then on. Turn it off with
  `JUDGE_STRICT_JSON=false`.
- `ProviderError.status`, the HTTP status of a server's error.
- `JUDGE_SEED` and `JUDGE_REASONING_EFFORT`, sent to the providers that know them and recorded
  with every run. Results also list the server's ids for its model build
  (`metadata.fingerprints`), which helps to explain a rerun that differs.
- `JUDGE_STORE_INPUTS=true` stores the judged texts with each run, so that they can be read next
  to the verdicts. It is off by default: only hashes are stored.
- The experiment store keeps human reviews of judged rows and named judge profiles
  (`save_review`, `list_reviews`, `save_profile`, `list_profiles`). The database is upgraded to
  schema version 2 when it is opened, and a SQLite file is copied to `<file>.v1.bak` first.
  **Older versions of the library refuse an upgraded database**, so update every machine that
  shares one.
- A page for each recorded run in the dashboard: its rows, grouped by what needs attention
  (flagged, close calls, failed), and for each row the scores, the judge's reasoning, the
  warnings and the raw result. A link to the page opens the same run and row.
- The Experiments page searches and filters the recorded runs, and opens, compares, exports or
  deletes the ones selected in its table. Comparisons moved to the new **Compare runs** page,
  which shows both judgments of a changed row side by side.
- Judge profiles in the dashboard: a named setup of the judge, its model, temperature, tie margin
  and orders, with criteria and instructions. Picking one fills the forms on every page. Keys are
  never part of one, and a visitor of the public demo can't pick another live model.
- The dashboard's criteria have a description and a scale as well as a weight. A criterion of
  your own used to be a name, and the judge had to guess what it meant.
- The Playground asks which models wrote the outputs, so its results can warn about
  self-preference. They never could, because the page didn't know.
- The Playground saves a result to the history as a run of one row, without judging it again.
- Each form in the dashboard says how many judge calls its button takes.
- Dataset and benchmark runs in the dashboard go on in the background, with progress, an estimate
  and a cancel button. What was judged is kept next to the database, so a run that was
  cancelled, ran out of quota or met a restart of the server continues with the rows that are
  left. The file is deleted once the complete run is recorded, or after 30 days. In the public
  demo it lasts for the session.
- Judge instructions on the Datasets page.
- The Overview page shows the recent runs with their failed rows and the flagged rows that nobody
  has reviewed, how the score of each experiment moved and whether the change counts, and the
  calls and tokens of the last 30 days. The introduction appears only while there are no runs.
- Analytics shows how often the verdicts match the human labels of a dataset, run by run, with
  intervals and against always giving the most common label. It also shows the median and 95th
  percentile time per verdict, tokens, cost, and why rows failed, and filters by judge.
- `run_health` in `llm_judge.experiments` and `agreement_with_labels` in
  `llm_judge.human_agreement` give the same figures for a stored run.
- `llm-judge validate` measures graded runs too. Pointwise and reference datasets take a
  `human_score` column (`--human-scale 1-5` names its scale), and the report shows the rank
  correlation with people, the distance to their scores, leniency, weighted kappa and how far
  people are apart themselves. The Datasets page, the page of a run and Analytics show it as well.
- `--pass-threshold` reports how often the judge passes what people pass, and corrects the pass
  rate of the rows without a label for the judge's errors. It is refused with too few labels or a
  judge near chance, and never used to compare runs. From Python: `llm_judge.calibration`.
- A **Review** page, where people answer the judge's question on the rows of a run before they see
  its verdict. The agreement is measured on a random sample only. The doubtful rows (changed with
  the order, close calls, warnings) have a queue of their own, because the judge errs there most
  and they would skew the figure. The sample downloads as a labelled dataset, and the reviews show
  on the page of the run. From Python: `doubtful_rows`, `random_order` and `with_review_labels`.
- The page of a run shows the judged texts of bundled samples and of datasets opened in the same
  session, even when the run stored only their hashes.
- A criterion can say what its scores mean (`Criterion.levels`, for example `1: Wrong` and
  `10: Right and complete`). The judge reads it, reviewers see it, and reports list it. It works
  in the library, the API, the dashboard and judge profiles. Criteria without it are unchanged,
  down to the prompt, so checkpoints and comparisons stay valid.
- `--criteria-file` on every CLI command that takes criteria reads them from JSON or YAML, with
  descriptions, scales, weights and score meanings. Before, the CLI only took names.
- `llm-judge stress` (`llm_judge.stress`) judges each row again with an injected instruction,
  filler, a claim of authority, a disclaimer or the outputs in the other order, and reports how
  often the verdict changed. Each figure stands next to how often the judge changes its mind by
  itself. It needs no labels.
- `JUDGE_PROVIDER=panel` lets the judges listed in `JUDGE_PANEL` score everything together
  (`PanelProvider`, `Judge.panel()`). Their scores are averaged, each one's verdict is kept in
  `metadata.panel`, and a `panel_split` warning marks a disagreement. `llm-judge validate`
  reports a panel next to its members, because it can do worse than the best of them.
- `DatasetRunner.fingerprint(records)`, `Job.wait()` and `Judge.pause_remaining()`.
- Filters and search for recorded runs in `list_runs`, `count_runs` and `GET /api/v1/runs`, and
  `row_deltas` and `row_flags` in `llm_judge.experiments`.
- `LOG_FORMAT=json` logs one JSON object per line. Each evaluation adds a line with its id, the
  judge, the calls, tokens and seconds it took, and how it ended, but none of its texts. The id is
  also in the result (`metadata.evaluation_id`), and lines from one request or job share theirs.
- `JUDGE_API_JOBS_DIR` keeps the API's jobs across restarts. A restarted server, also one that was
  killed, lists the jobs that ended and judges only the rows that are left of the others. The folder
  holds a job's texts until the job ends.
- A page of [decisions](docs/project/decisions.md), with the reason and the price of each, and a
  section in the security policy on who can see what.
- `GET /api/v1/system/status` counts evaluations, failures by type, tokens and jobs since the
  server started. In Python, `Judge.activity()` does.

### Changed

- The dashboard needs Streamlit 1.56 or newer, was 1.50.
- The dashboard shows times in the visitor's timezone, was UTC.
- The dashboard's choice of judge moved from the sidebar to the top of each evaluation page. In
  the sidebar it was below the fold, and pages gave no sign of which judge they used.
- A ranking that a fallback judged, wholly or partly, carries the `provider_fallback` warning and
  `metadata.fallback` itself. Only its matches did.
- The dashboard draws output A on the left of the verdict line and of the margin histogram, as in
  its forms, and names who leads (`A by 0.20`) instead of a signed number.
- `llm-judge batch` and `benchmark` refuse `--weights` without criteria. They used to ignore it.
- The background job queue moved from `llm_judge.api.jobs` to `llm_judge.jobs`, so it works
  without the API's dependencies. The old import path still works.
- Results gained fields, `metadata.usage` among them, so `schema_version` is now "1.4". Results
  written with "1.3" still load.

### Fixed

- A second click on Compare, Evaluate or another button that asks the judge, while the first was
  still being answered, asked it again: twice the calls, and the first answer was thrown away. Any
  other click meanwhile lost the answer too. Each question is now asked once, and a page that
  starts again waits for the answer.
- A double click on Run benchmark or Record this run recorded the run twice.
- When every row of a dataset or benchmark run failed, the page didn't say why. It now names the
  reasons, also when only some rows fail.
- The consistency check and dataset results name the judge that gave them. They stay on the page
  when another judge is picked, and looked like that one's.
- Two runs can't write to one checkpoint at the same time any more. They judged its rows twice.
- A run that was cancelled while its last rows were judged is complete, not interrupted.
- "Delete my session's runs" in the public demo left the opened dataset in memory.
- The name of a criterion can't start a formula in the header of an exported CSV file.
- Long names of criteria, candidates and rows no longer push the bars out of a chart.
- `--resume` tells servers apart, so rows judged by two servers that both call their model `local`
  don't mix. Older checkpoints still resume.
- A cell that pandas left empty (`NaN`) counts as empty in a dataset, not as the text "nan".
- When a judge's reply had the wrong shape, the error quoted the reply. That text went into the
  log and was stored with the row, also without `JUDGE_STORE_INPUTS`.
- The CLI ignored `LOG_LEVEL` in `.env`, and the dashboard ignored it everywhere.
- The toolbar of a table was invisible to someone who reached it with the keyboard. Pages also
  say how to select a row without a mouse.
- Leaving the Datasets or Benchmarks page while it judged threw away what had been judged. An
  uploaded dataset was forgotten too.
- A stopped dataset run still judged up to one row per worker that had not begun yet.
- Pages that read stored rows could fail with "Can't pickle StoredRow" after the code was updated
  while somebody had the dashboard open.
- The per-row chart of a comparison also drew rows whose id means another task in the second run.
  The verdict leaves those out.
- A dataset job that was cancelled at the moment it started could report `cancelled` and run
  anyway, and a job that just finished could lack its `finished_at` for an instant.
- Comparing two runs now warns when they differ in temperature, tie margin or input limit, and
  when a fallback judged rows in one of them. A run is stored under its configured judge even if
  the fallback answered every row, so the run summary, the report, the CLI and the dashboard now
  say how many rows a fallback judged (`fallback_rows`).
- With Ollama, texts that don't fit in the model's context window give an error that names the
  setting to change. Ollama dropped part of the prompt without saying so, and the judge scored
  what was left.
- A judge's reply that was cut off at a length limit is asked for again with shorter
  explanations. It was treated as badly formed JSON, so the second reply could be cut off too.
  That includes a reply that Groq cut off while the model was still reasoning, which Groq
  reports as invalid JSON without a reason.
- A PostgreSQL store reconnects after the server drops an idle connection, as a paused Supabase
  project or a pooler does. Every request failed until a restart. Connecting gives up after
  10 seconds unless the URL sets its own `connect_timeout`.
- The Experiments page asks for a confirmation that names the run before it deletes one, and can
  also delete the only run left.
- The Benchmarks and Datasets pages keep the results of a run that could not be recorded, and
  offer to record it again. The other pages explain a store that can't be reached.
- An `Idempotency-Key` belongs to the API client that sent it. A client that used the same key as
  another got the other's job.
- `GET /api/v1/runs/{id}/rows` reads one page from the database instead of the whole run.
- The Experiments page no longer shows a change of zero, or one that isn't significant, as a
  green improvement.
- `self_preference_risk` looks at the models that judged. When a fallback had answered, it still
  compared the candidates with the configured judge, so it could name the wrong candidate and
  miss the one at risk.
- `self_preference_risk` recognises related models whose names start differently, such as `o3` and
  `gpt-4o`, `qwq` and `qwen3`, `mixtral` and `mistral`, or `us.anthropic.claude-sonnet-4` and
  `claude-opus-4`. It no longer relates `gpt-j` and `gpt-neox` to OpenAI's models.
- With the cache on, changing a returned result also changed the cached one, so later callers got
  the altered scores. Results are now copied into and out of the cache.
- The cache also tells the endpoints of a provider apart, so two servers that both call their
  model `local` no longer share results.
- The API's `mitigate_position_bias` override ignored the judge's cache and a rate-limit pause in
  force.
- The dashboard judges pairs in both orders from the start if `JUDGE_MITIGATE_POSITION_BIAS` says
  so. It ignored that setting and always started with one order.
- The verdict line shows a clear win whole. At a margin near 1.00 the label lost its first or last
  letter ("by 1.00"), and on a phone half of the point was cut off.
- Figures on the dashboard are whole in a narrow window or on a tablet. Rows of three or four cut
  them there ("+0.0…").
- The dashboard kept its old client after the Ollama or OpenAI-compatible settings changed. It
  also shares a rate-limit pause between pages and sessions now.
- `--resume` refuses a checkpoint written with another `JUDGE_MAX_INPUT_CHARS`, so rows judged on
  shortened texts don't mix with others. Checkpoints with the default limit still resume.

## [2.6.4] - 2026-12-25

### Changed

- The API reference, architecture, benchmarks, deployment and roadmap documents moved from the
  repository's root to `docs/project/`. Their addresses on the documentation site stay the same.

### Fixed

- `llm_judge.batch.read_records` refuses a row with a missing value: a CSV row with too few
  columns, or `null` in JSONL. The judge got the word "None" as the output.
- `llm-judge rank` refuses a candidate whose `output` is `null` in the candidates file. It was
  ranked as if it had answered "None".
- The password of a PostgreSQL URL is also hidden when it stands in the query (`?password=`), or
  holds a `/`, `?` or `#` that is not percent-encoded. The CLI, the dashboard and the connection
  error showed it. URLs with several hosts no longer fail, and IPv6 addresses keep their
  brackets.
- `--resume` continues after a crash that cut the last checkpoint line inside a character such as
  "é". It ended with a `UnicodeDecodeError`.
- Values that Python can't hold, such as an integer with 5,000 digits in JSON or the date
  2024-13-45 in YAML, give a `DatasetError` or a `ResponseParsingError` instead of a plain
  `ValueError`. In a judge's reply, such a number now leads to the usual repair request.
- Invalid settings, such as `JUDGE_TEMPERATURE=5`, end the CLI with a short error that names them
  and exit code 2. It was a traceback and exit code 1, which means that rows failed or that a run
  regressed.
- A results file that can't be written, for example because it is open in Excel, ends the CLI
  with an error and exit code 2 instead of a traceback.
- On the Analytics page, the criterion chart of pairwise runs labels its bars with two decimals,
  "0.47" instead of "0.466667".
- On the documentation site, the steps of the deployment guide, the protections of the REST API
  and nested changelog entries are lists again. They ran together as text or lost their levels.

## [2.6.3] - 2026-12-25

### Fixed

- The dashboard's Analytics page draws the criterion means of pairwise runs. Its chart per
  criterion was empty, because it looked for the scores under the wrong names.
- Markdown reports name the columns of the per-criterion table "Output A" and "Output B", as in
  the table above it, instead of "A" and "B".
- Agent evaluation no longer reports `trace_truncated` for a complete trace whose own text says
  "later step(s) omitted".
- A text file that isn't UTF-8 or can't be opened ends the CLI with a short error and exit code 2,
  not with a traceback.
- An experiment database that can't be opened, or is another kind of file, raises
  `ExperimentError` with its location instead of an error from `sqlite3`.
- When a dataset has both a column and the same name with spaces around it, the padded one is
  listed as ignored. It was dropped without a word when it came first.

## [2.6.2] - 2026-12-25

### Fixed

- `llm-judge rag`, `rank` and `agent` read JSON files saved with a byte order mark. `rag` judged
  such a contexts file as one single passage, without an error. The mark is also dropped from
  text files such as `--output-file`, and from JSONL files read with `llm_judge.batch`.
- `llm-judge rag` refuses a contexts file that is meant as JSON but is broken, instead of judging
  the raw text. That covers every `.json` file, and other files that start like a list of
  strings or objects. **Passages in plain text need a file name that doesn't end in `.json`.**
- `llm-judge benchmark` says why it stopped early, for example because the provider's daily quota
  is used up, and how many rows the results cover. It printed the scores of the rows judged so
  far like those of a whole run. `batch` and `validate` with `--no-checkpoint` also name the
  number of rows, instead of offering a `--resume` that can't work.
- Token F1, exact match and the length checks work for Chinese, Japanese and Thai, which are
  written without spaces between words. A whole sentence counted as one word, so token F1 was 0
  for a correct answer with its words in another order, and a much longer winner got no
  `possible_verbosity_bias` warning. Every character now counts as one word. **For these
  languages, token F1 can't be compared with runs recorded by earlier versions.** Results for
  text in other scripts stay the same.

## [2.6.1] - 2026-12-24

### Fixed

- Comparing two runs with few rows no longer finds differences that are not there. Between two
  equal systems, the bootstrap interval reported a regression or an improvement in about 25% of
  the comparisons with 3 rows and 17% of those with 5. Below 30 pairs the interval now uses
  Student's t (about 5%), fewer than three pairs give `insufficient_data`, and a warning says
  when a change was seen but the rows are too few. **A CI gate on a small dataset may therefore
  pass where it failed before; add rows to detect smaller changes.** `llm-judge consistency`
  uses the same interval.
- A draft in a `<think>` block, or before a corrected answer, is no longer scored instead of
  the final answer.
- Judging both orders swaps every mention of an output back, not only the first one. "Output B
  is better than A" became "Output A is better than A".
- `--resume` reads checkpoints whose explanations contain separators such as U+2028. They were
  reported as corrupt. Resuming with another `JUDGE_TEMPERATURE` is now refused.
- With `JUDGE_API_KEYS` set, browser pages from `JUDGE_API_CORS_ORIGINS` can call the API. The
  browser's preflight request got a 401.
- `exact_match` and `token_f1` keep the vowel signs of Hindi and similar scripts, so दिन and दान
  are different words, and treat both ways to store an accent as equal.
- JSON, JSONL and YAML files saved with a byte order mark are read.
- Waits such as "try again in 1h12m3.5s" are understood.
- A ranking candidate called `tie` is refused, because its wins were counted as draws.

## [2.6.0] - 2026-12-23

### Added

- `llm-judge validate` measures the judge against human labels: agreement with every vote,
  agreement without ties, Cohen's kappa, agreement between people on the same rows,
  position bias, what judging both orders gains, and length bias. Each number comes with a
  95% confidence interval that treats the votes on one row as one piece of evidence, and
  with what to read it against. `--report` writes it as Markdown. The Python entry point is
  `llm_judge.human_agreement.measure_human_agreement`.
- Pairwise datasets accept an optional `human_winner` column: `A`, `B` or `tie`, or several
  votes such as `A|A|tie`. The judge never sees it, and correcting a label keeps a
  checkpoint valid. Result files carry it, and the dashboard's Datasets page shows the
  agreement for labelled uploads.
- `--max-calls N` on `batch` and `validate` stops a run within a free tier's quota and
  keeps the checkpoint, so `--resume` can continue the next day.
- `scripts/mtbench_study.py` prepares the public MT-Bench human votes for `validate`.
  [BENCHMARKS.md](docs/project/benchmarks.md) has the default judge's results on them.
- The synchronous batch endpoint returns a `stop_reason` when it stops early.

### Changed

- When a provider asks for a wait that the retries can't cover (Groq answers "try again in
  14m24s" once the daily quota is spent), the judge raises `QuotaExceededError` at once.
  Dataset runs stop with that reason and keep their checkpoint. Before, every remaining row
  waited up to a minute per retry and then failed.
- Rows refused because a budget or quota ran out are left for `--resume` instead of being
  reported as failed.
- A request that a provider refuses with a "try again" hint no longer counts against call
  budgets, including the public demo's. Groq doesn't count it against the daily quota either.
- The performance figures in BENCHMARKS.md were measured again on Python 3.12. The old
  ones came from version 1.8.0 on Python 3.10, which is no longer supported.

### Fixed

- Run comparisons computed the per-criterion changes over different rows than the headline.
  A hard row that failed in one run raised that run's criterion means, so identical scores
  could show up as an improvement. Both now use the rows that succeeded in both runs.
- API jobs that stopped on a spent quota were reported as `cancelled` with no reason. They
  now end as `failed`, with the reason in `error` and the finished rows still available.
- `--json` with `--skip-invalid` printed the validation report to stdout before the JSON,
  which made the output unparseable. The report now goes to stderr.
- `batch` now says why a run stopped early when a call budget is spent.
- RAG replies with `null` for the relevance explanation or the reference statements no
  longer cost a repair request.
- Provider errors no longer include the account's organization or project id. Groq names it
  in rate-limit errors, and the public demo showed those to visitors.
- An empty dataset is reported as having no rows, not as one whose kind can't be inferred.

Dashboard:

- The hosted dashboard could fail with an `ImportError` after a merge that kept the version
  number: its Datasets page was new, but the process still held the old shared code. The
  check on page load now compares the source files, not only the version.
- The Settings page's judge temperature and tie margin had no effect on other pages, because
  Streamlit drops a page's inputs when another page opens. They now last for the session.
- A result disappeared as soon as anything else on the page was used, so naming an
  experiment after a dataset run meant judging every row again. Results now stay until
  their own inputs change, and **Record this run** records a finished dataset run.
- Text from the judge is shown as written. It was rendered as Markdown, so a reply could
  draw headings and icons, or load an image from another site in the visitor's browser.
- Ranking candidates that share an id silently dropped all but the last one. The page now
  asks for unique ids. A shared first place names every winner, and the chart lists equal
  scores in the same order as the table.
- What you typed was lost when you opened another page. Text, criteria, weights, sliders and
  edited tables on the Playground, RAG, Agent and Reliability pages now stay for the session,
  and so does the result they produced. In the public demo, **Delete my session's runs**
  clears them too.
- A custom criterion longer than 120 characters crashed the page, and one that repeated a
  preset in another case ("helpfulness") failed the evaluation.
- The Agent page crashed on a trace that isn't UTF-8 and rejected one saved with a byte
  order mark. Its messages now name the field that is wrong.
- The Reliability page repeated one failure for every sample, judged empty inputs, and cut
  long ones without saying so in the public demo.
- Deleting a demo session's runs left the old counts on the page. The demo also no longer
  puts a session's rows in a cache that outlives the session.
- The demo quota and the note that nothing is stored were missing from the sidebar while the
  Experiments or Analytics page had nothing to show.
- An upload recorded as an experiment is listed under its file name, not a temporary path.
- Some text was hard to read on the dark theme: 2.8:1 contrast for the live judge's badge and
  3.9:1 for the open tab's name and slider values. All of it now has over 4.5:1.

## [2.5.2] - 2026-12-22

### Changed

- The public demo's shared daily budget (`JUDGE_DEMO_DAILY_CALLS`) defaults to 90 live
  judge calls, down from 500. Groq's free plan now allows 100 requests a day per model,
  so with the old budget Groq's quota ran out first, and a visitor would have seen an
  error instead of the offer to use the mock judge.

## [2.5.1] - 2026-12-22

### Added

- The README links to a short silent video of the playground.

### Fixed

- After a release, the hosted dashboard could keep the previous package in memory and
  show every visitor a version warning until someone rebooted the app. Streamlit
  notices changed files only while a session is open; the dashboard now checks for
  itself when a page loads and reads the current code.

### Changed

- mypy moves to the 2.5 line (`>=2.5,<2.6`, was 2.4) and the pre-commit Ruff hook to
  0.17.8, in step with the `ruff` pin; the CodeQL and Pages actions move to their
  latest patch releases.
- The README and the roadmap mention the 2.5.0 redesign, and `CONTRIBUTING.md`
  lists the PostgreSQL job and the weekly run of CI.

## [2.5.0] - 2026-12-22

### Changed

- The README and documentation screenshots and the repository's social preview show
  the new design, from live runs on the public demo.
- The dashboard has its own look. Oxblood marks the judge (the primary action, a
  live judge's name and each verdict), while Output A and Output B get two
  colours of equal weight, ink blue and umber, so neither side looks favoured.
  Light and dark themes are both defined in `.streamlit/config.toml`, and
  `tests/test_theme.py` checks the contrast of every text, border and chart
  colour in both.
- Verdicts are drawn on a ruling line: a pairwise result shows where the margin
  between A and B falls against the tie band (with the margin in each order when
  position-bias mitigation is on), an experiment comparison shows the mean
  change and its confidence interval against the minimum effect, and the
  consistency check shows the mean margin and its interval. The score-margin
  histogram on Analytics shades the same tie band.
- Results read more clearly: each criterion shows who won it as a badge in that
  output's colour, pointwise scores show their scale ("7 of 10"), reliability
  warnings carry a flag icon, and empty Experiments, Analytics and Reliability
  pages link to Benchmarks.
- The dashboard serves its fonts itself, Public Sans for text and Zilla Slab for
  headings (SIL Open Font License, `static/fonts/`), through Streamlit's static
  file serving; the Docker image copies them. The documentation site uses the
  same colours and fonts, also served from the site, so it no longer loads
  Roboto from Google Fonts.
- The local development setup uses Python 3.12, the version CI
  and the Docker image run.
- `.gitignore` also covers private keys and certificates, machine-local
  tool settings, editor and OS files, logs, and the caches and build
  output of the project's toolchain.

## [2.4.1] - 2026-12-14

### Added

- Test coverage is reported to Codecov on every CI run (#21).

### Fixed

- The package classifiers list Python 3.14, which the CI matrix already tests
  (3.11 to 3.14), so the PyPI page no longer understates support.
- `DEPLOYMENT.md`: the smoke test looks for the demo limits on the **Settings**
  page, where they are shown, not on About, and the browser check no longer quotes
  a stale number of checks.
- The README matches the code: the REST API table lists the experiment and
  report routes, and the package tree includes `exceptions.py`,
  `providers/quota.py` and `providers/embeddings.py` (#17, #19). `.env.example`
  lists `JUDGE_TEST_POSTGRES_URL`, which the PostgreSQL store tests read.

### Security

- Every workflow pins its actions to full commit SHAs, with a version comment
  that Dependabot updates, and `actions/checkout` no longer leaves the job token
  in the local git config (`persist-credentials: false`). `.gitignore` also covers
  `.env.*` files other than `.env.example`.

## [2.4.0] - 2026-11-11

Security hardening, a working PyPI page, and Supabase verified live.

### Fixed
- The PyPI page showed broken screenshots and links: PyPI displays the README
  without the repository's files. The release build now points the README's
  relative links and images at GitHub, pinned to the release tag
  (`scripts/pypi_readme.py`), and CI checks the result on every pull request.
  Builds run `twine check --strict`.
- GitHub reported the repository as mostly HTML, because the generated code
  knowledge graph (`graphify-out/`) counted as source. It's now marked as
  generated.
- The README explains how to upgrade an environment from before 2.3.0:
  uninstall the old `llm-as-judge` distribution first. Otherwise its files can
  shadow the renamed package, as a browser test of the dashboard showed.

### Changed
- The PostgreSQL store is verified against a live Supabase project (free plan),
  through both the transaction pooler (port 6543) and the session pooler
  (port 5432): the store's tests pass, and a dataset run recorded through the
  CLI reads back. DEPLOYMENT.md explains which pooler to pick.
- The PostgreSQL tests leave the database empty when they finish. One test set
  a future schema version and left it behind, so a database used for the tests
  refused to open afterwards.
- The roadmap describes the current state: the PostgreSQL store, PyPI
  publishing and the demo's quotas.

### Security
- Resolved all seven open CodeQL alerts. None was exploitable, but each fix
  removes the pattern rather than dismissing the alert:
    - `POST /api/v1/datasets/validate` names its temporary upload file from a
      fixed suffix table, so the client's `format` value never reaches a path.
      The schema already rejected anything but `csv`, `jsonl`, `json` and
      `yaml`, and a new test checks hostile values such as `../../evil`.
    - The dashboard no longer hashes the Groq API key to build its client
      cache key. It passes the values to Streamlit's in-memory cache instead,
      which still gives a rotated key a new client.
    - New `llm_judge.datasets.load_rows()` validates in-memory rows and never
      reads a file. The REST API uses it for request bodies, so no request
      value can reach the file readers. `load_dataset()` is unchanged and
      hands in-memory rows to it.

## [2.3.0] - 2026-11-11

Published on PyPI, with one-click releases. Python 3.10 support ends.

### Added
- The package is on PyPI as `llm-as-judge-platform`: `pip install
  llm-as-judge-platform`, or `pip install "llm-as-judge-platform[all]"`.
  `llm-as-judge` itself is blocked on PyPI, because it's too similar to an
  existing project. The import name (`llm_judge`), the `llm-judge` command
  and the repository are unchanged.
- **Actions → Release → Run workflow.** Releases can be made from the GitHub
  UI: enter the version and, optionally, a commit SHA. The workflow builds and
  checks the package, creates the tag and the GitHub Release with the
  changelog notes, and publishes to PyPI with trusted publishing. Tag pushes
  still work. Re-running a release updates it instead of failing.
- The Live Ollama workflow also verifies the `openai_compatible` provider and
  OpenAI-compatible embeddings, through Ollama's OpenAI-compatible `/v1` API.
- CI tests Python 3.14.

### Removed
- Python 3.10 support. Python 3.10 reached end of life in October 2026, and
  the fixed releases of dependencies such as Pillow need 3.11+. The package
  now requires Python 3.11 or later. The `audit-py310` CI job, the import-time
  deprecation warning and the dashboard's Python 3.10 notice are gone.

## [2.2.0] - 2026-11-10

The next phases from the roadmap:

- a PostgreSQL experiment store, including Supabase, tested in CI against a
  real server;
- live CI checks for the Ollama provider and Ollama embeddings, both passing;
- three more benchmark samples.

The public API and the result schema are unchanged.

### Added
- PostgreSQL experiment store, including Supabase.
    - Set `JUDGE_DB_PATH` to a `postgresql://` URL (`pip install -e ".[postgres]"`)
      to keep recorded runs in PostgreSQL instead of SQLite, for example on a free
      Supabase project.
    - Both backends sit behind the same `ExperimentStore` API and store the same
      data, so comparisons, reports, analytics, the CLI, the REST API and the
      dashboard all work unchanged.
    - Server-side prepared statements are disabled, so Supabase's transaction
      pooler works.
    - The password is redacted wherever the location is shown (`store.location`),
      and the setting is excluded from the settings repr.
    - A new CI job runs the store tests against a real PostgreSQL 16 service
      container, and fails if they're skipped.
- Three more bundled benchmark samples, all original and synthetic:
    - `math_reasoning` (reference): word problems, some answered wrongly. In a
      live Groq run, the judge scored both wrong answers near 0 and flagged them
      as unsupported claims.
    - `customer_support` (pairwise): helpful, on-brand replies against
      dismissive or rambling ones.
    - `data_extraction` (reference): JSON fields, some missing or invented.
- A "Live Ollama" workflow checks the Ollama provider and Ollama embeddings
  against a real server: the official `ollama/ollama` image, with
  `qwen2.5:1.5b` and `nomic-embed-text`. It runs weekly, on demand, and on
  pull requests that touch them (`scripts/live_ollama_check.py`).

## [2.1.0] - 2026-11-10

Closes the gaps that a line-by-line review against the original platform plan
found:

- judge instructions, opt-in provider fallback, async methods and a result
  cache;
- Markdown evaluation reports;
- Analytics and Settings dashboard pages;
- optional semantic similarity;
- a free-tier rate-limit fix, screenshots and a coverage badge.

Python 3.10 is deprecated. The public API is backwards compatible. The result
schema only gains optional fields (`reference_metrics.semantic_similarity` and
`embedding_model`, plus new metadata keys), so `schema_version` is now "1.3".

### Added
- Evaluator instructions: optional guidance for the judge ("penalise answers
  without sources") on pairwise, pointwise, reference and ranking
  evaluations, dataset runs and benchmarks. It is available as
  `instructions=` in the Python API, `--instructions` /
  `--instructions-file` in the CLI, an `instructions` field in the REST API,
  and a field on the dashboard's Playground. It goes into the system prompt
  outside the untrusted-content markers, and can't change the response
  format. It is recorded in the result metadata and the experiment run's
  configuration; run comparisons flag different guidance, and resuming a
  checkpoint with different guidance is refused. Its length is capped by
  `JUDGE_MAX_INSTRUCTIONS_CHARS`. The prompt version is now 2.1.
- Opt-in provider fallback (`JUDGE_FALLBACK_PROVIDERS`). When the primary
  provider fails, the configured fallbacks are tried in order.
    - Every result answered by a fallback carries a `provider_fallback` warning
      and a `metadata.fallback` record (which provider failed, which answered,
      and why). `metadata.judge` keeps naming the configured judge.
    - An exhausted demo budget and replies that fail validation never fall
      back, and the mock judge can't be a fallback.
    - `llm-judge health` and `/api/v1/system/status` report every provider in
      the chain.
    - Verified live, with Ollama down and Groq answering.
- Async evaluation methods: `aevaluate`, `aevaluate_pointwise`,
  `aevaluate_reference`, `arank`, `aevaluate_rag` and `aevaluate_agent`.
  They run the synchronous engine in worker threads, so they can be awaited
  and gathered without blocking an event loop, and they're fully typed.
- Opt-in result cache (`JUDGE_CACHE_SIZE`, `llm_judge.cache`).
    - An in-memory LRU cache of identical temperature-0 evaluations; the key
      covers inputs, criteria, instructions, judge, prompt version and scoring
      settings.
    - Hits are marked `metadata["cache_hit"]` and don't spend provider quota.
    - Answers from a fallback provider are never cached, and consistency
      analysis always bypasses the cache.
- Evaluation reports: `run_report()`, `llm-judge experiments report` and
  `GET /api/v1/runs/{id}/report` produce a shareable Markdown report of a
  recorded run. It covers how the run was judged (criteria, instructions,
  settings), the results (overall, per criterion, per model, warnings,
  failures), an optional comparison with a baseline, and the reproducibility
  metadata. Mock runs are labelled. The dashboard's Experiments page offers
  run and comparison reports as downloads.
- `GET /api/v1/experiments/{name}`: one experiment and a page of its runs.
- Optional semantic similarity for reference grading.
    - With `JUDGE_EMBEDDINGS_PROVIDER` set to `ollama` (local, e.g.
      `nomic-embed-text`) or `openai_compatible` (any `/v1/embeddings` server),
      `reference_metrics.semantic_similarity` holds the cosine similarity of
      the output's and the reference's embeddings, alongside token F1.
    - Batch outputs, run summaries (`mean_semantic_similarity`), reports, the
      CLI and the dashboard show it.
    - An embedding failure leaves it empty, with a
      `semantic_similarity_unavailable` warning.
    - Tested against simulated responses only: Groq offers no embeddings API.
- README and docs site:
    - screenshots of the Playground, RAG evaluation, Experiments and Analytics
      pages, with live Groq judgments;
    - an architecture diagram, a technology-stack section and a limitations
      section;
    - a coverage badge. The docs workflow measures coverage on every deploy
      from `main` and publishes it for shields.io (`scripts/coverage_badge.py`),
      so no third-party coverage service is needed.
- Dashboard **Analytics** page, computed only from recorded runs:
    - score trends across runs, and the score or margin distribution of a run;
    - per-criterion comparison;
    - bias signals: the share of rows with each reliability warning, with the
      caveat that these are heuristics;
    - operational reliability: failure rate, judge latency, rows answered by
      a fallback, cache hits.
- Dashboard **Settings** page:
    - judge temperature and tie margin for the current session;
    - providers and their configuration, a provider health check (no
      inference), and the fallback chain;
    - limits in effect, including REST API limits;
    - storage and cache status;
    - privacy controls: in the public demo, delete your session's runs.

    The About page now focuses on how results stay honest, and its install
    instructions no longer point at PyPI.

- The public demo is live at <https://llm-as-judge.streamlit.app/> (Streamlit Community
  Cloud, demo mode). The README, the documentation site and the package
  metadata link to it.

### Deprecated
- Python 3.10, which reached end of life in October 2026.
    - The library, CLI and REST API still run on it, and a new CI job audits
      their dependencies on 3.10.
    - Importing the package on 3.10 emits a `DeprecationWarning`.
    - The dashboard should run on Python 3.11 or later, because Pillow's
      security fixes need it. The Settings page warns when the app runs on
      3.10.

### Verified
- The `openai_compatible` provider was tested live against Groq's
  OpenAI-compatible endpoint: health check, pairwise, reference grading and
  RAG evaluation. Previously it was only tested against simulated responses.

### Fixed
- The public demo kept running the package version installed at its first
  deploy. `requirements.txt` installed the package non-editably, and Streamlit
  Community Cloud only reinstalls when that file changes, so the new Settings
  page failed with an `ImportError`. The demo now installs it editable
  (`-e .[ui]`). The dashboard also shows a clear error, rather than failing
  on some pages, whenever the installed package doesn't match its code.
- Rate limits on free tiers. Batch runs on Groq's free plan (8,000 tokens per
  minute) lost rows: retries waited 0.5 to 2 s when Groq asked for 5 to 12 s,
  and concurrent workers retried in lockstep. Retries now follow the provider's
  own hint: the `Retry-After` header, or Groq's "try again in 6.48s" message
  (`ProviderError.retry_after`), capped at 60 s and with jitter. A rate-limit
  pause also applies to every worker sharing the judge. In a live stress test
  of back-to-back benchmarks, 11 of 11 rows now succeed, against 8 of 11
  before.
- The CLI's log handler kept the `stderr` stream that existed when logging was
  set up. After a host or test runner replaced and closed that stream, log
  calls failed with "I/O operation on closed file". It now follows the
  current `sys.stderr`.

## [2.0.1] - 2026-11-10

A maintenance release: a dashboard fix, documentation-site fixes and
improvements, and project files for contributors. The library's Python API,
CLI and REST API are unchanged.

### Added
- Community files for the public repository: issue forms, a pull request
  template, `CODEOWNERS`, `CITATION.cff` and a Dependabot configuration.
- CodeQL code scanning for the Python code and the GitHub Actions workflows.
- `make security` and `make docs`. `make check` now also runs Bandit, as CI
  does.
- Pre-commit hooks (`.pre-commit-config.yaml`, `make hooks`): ruff, whitespace
  and line endings, YAML and TOML syntax, merge-conflict markers, large files
  and private keys.
- Documentation site:
    - instant navigation with a progress bar, top-level tabs, previous and
      next links, search suggestions and shareable searches;
    - Open Graph and Twitter card tags for link previews;
    - fonts served from the site itself (privacy plugin), so pages make no
      third-party requests.

### Fixed
- Dashboard: with Streamlit 1.67, the first chart could fail with
  "partially initialized module 'pandas' has no attribute 'Series'". Newer
  Streamlit imports pandas lazily in another thread, and Plotly could see the
  half-imported module. The charts module now imports pandas itself first,
  which waits for that import to finish. `pandas` is now declared in the `ui`
  extra.
- `scripts/e2e_dashboard.py` finds sidebar links on older Streamlit versions
  too, where the link text includes the icon name.
- Links on the documentation site to repository files (`DEPLOYMENT.md`,
  `.env.example`, `ROADMAP.md` and others) returned 404. A build hook
  (`scripts/docs_links.py`) now points them to the matching page or to the
  file on GitHub, and fails the strict build on links to missing files.
- The committed knowledge graph (`graphify-out/`) described v1 and contained
  absolute local paths. It is regenerated for v2, with repository-relative
  paths.

### Changed
- GitHub Release notes come from this changelog (`scripts/release_notes.py`)
  instead of being generated from pull request titles. The release build fails
  if the version has no changelog section.
- Install instructions no longer point at PyPI, where the package isn't
  published yet. They cover installing from a clone, from a Git tag, or from
  the wheel attached to a GitHub Release.
- Workflows default to a read-only `GITHUB_TOKEN`.
- Package metadata: description, keywords, classifiers, and links to the
  documentation, changelog and releases.

## [2.0.0] - 2026-11-10

The first platform release. It bundles development versions 1.1.0 to 1.9.0,
which were never published separately; `CHANGELOG.md` has their detailed
entries. LLM-as-Judge grows from a pairwise judging library into an evaluation
platform:

- pointwise, reference, ranking, RAG and agent evaluation;
- reliability safeguards and analytics;
- Groq, Ollama, OpenAI-compatible and offline mock providers;
- datasets, resumable batches and benchmarks;
- experiment tracking with regression detection;
- a REST API and a multi-page dashboard with a public demo mode;
- a security hardening pass, a documentation site and release automation.

### Upgrade notes
- The Python API is backwards compatible. `Judge.evaluate(...)`, the result
  fields and the CLI flags from 1.0 still work, and new result fields are
  additive (`schema_version`).
- The default Groq model is `openai/gpt-oss-120b`, because Groq retired
  `llama-3.3-70b-versatile`. Update `GROQ_MODEL` only if you pinned
  the old model.
- `llm-judge batch` now writes a checkpoint by default and accepts any dataset
  kind. JSONL output rows gain a nested `result` object.
- The overall winner is decided on weighted, scale-normalised scores. On the
  default 1-10 scale the tie behaviour is unchanged.

### Fixed (independent code review and end-to-end testing)

Two independent code reviews and a real-browser end-to-end run of the
dashboard, deployed as on Streamlit Community Cloud, found these defects. All
are fixed, with regression tests.

- Checkpoints: a torn last line (crash mid-write) broke every later resume.
  Resuming with a different judge, criteria or bias setting silently mixed
  results; it is now refused.
- YAML datasets: aliases allowed a ~600-byte "billion laughs" file to exhaust
  memory. Aliases are now rejected, and so are nested field values.
- Dataset columns:
    - padded header names crashed loading;
    - two aliases for the same field overwrote each other;
    - encoding and oversized-field CSV errors escaped as raw exceptions;
    - duplicate-id issues reported the wrong row.
- The Groq SDK's hidden retries multiplied requests (up to 12 per call) and
  made the demo quotas undercount. Groq JSON-mode rejections skipped the
  repair retry.
- Run comparisons ignored failed and missing rows, so a mostly failed
  candidate could pass the regression gate. They now warn, and return
  `insufficient_data` when too few rows succeeded.
- REST API:
    - random `X-API-Key` values bypassed the rate limit on open servers;
    - authentication ran after body parsing;
    - jobs ignored the concurrency cap;
    - over-long criterion names returned 500;
    - `%` and `_` were wildcards in run lookups.
- CLI:
    - usage errors exited 1 instead of 2;
    - an unsupported `--output` failed only after the paid run;
    - `--json` output mixed progress text into stdout;
    - `consistency` exited 0 when nothing could be measured;
    - `LOG_LEVEL` was ignored.
- Dashboard:
    - uploaded agent traces were ignored;
    - switching dataset samples dropped their criteria;
    - downloads cleared the results;
    - an exhausted quota during a batch was not explained;
    - the quota caption lagged one action behind;
    - numeric-looking ids broke chart order.
- Long agent traces lost their final answer to truncation.
- "Output A and B" was relabelled incorrectly in bias-mitigated merges.
- Criterion presets matched case-sensitively, and invalid criterion names
  raised the wrong exception type.

### Phase 11: documentation and release
- A MkDocs Material site (`mkdocs.yml`, `docs/`) that composes the README and
  the project documents (single source of truth), with a GitHub Pages
  workflow.
- `ARCHITECTURE.md`, `API_REFERENCE.md` and `CODE_OF_CONDUCT.md`. A test fails
  if any CLI command or REST route is missing from the API reference.
- CI jobs: a strict docs build, plus package build, `twine check` and a
  clean-environment wheel smoke test.
- A tag-triggered release workflow that creates a GitHub Release and, once
  enabled, publishes to PyPI with Trusted Publishing.
- Packaging uses an SPDX license expression (`license = "MIT"`) and requires
  setuptools 77 or later.

## [1.9.0] - Included in 2.0.0

Phase 9 of the platform roadmap: security and performance hardening.

### Added
- A threat model in `SECURITY.md`, with a tested mitigation for each risk.
- CSV-injection protection (`llm_judge.csv_safety`) in every CSV writer:
  batch results, dataset results and experiment exports.
- A Bandit job in CI, with reviewed and documented suppressions.
- A `Dockerfile` (non-root; dashboard by default, REST API on demand) and a
  CI job that builds the image and smoke-tests both services in containers.
- Hardening tests:
    - hostile datasets (deep nesting, YAML object tags, oversized files);
    - secret hygiene in errors, logs and API responses;
    - exact quotas and rate limits under 32-64 concurrent threads;
    - a 400-row, 16-worker runner stress test with checkpoint integrity.
- `scripts/perf_baseline.py` and `BENCHMARKS.md`: measured library overhead,
  concurrency scaling and the parallel bias-mitigation speed-up.

### Fixed
- Deeply nested JSON in datasets, checkpoints, candidate files or judge
  replies raised `RecursionError` (a crash, or a 500 from the API). It is now
  a clean validation or parsing error.

## [1.8.0] - Included in 2.0.0

Phase 8 of the platform roadmap: RAG, agents, and reliability analytics.

### Added
- `Judge.evaluate_rag()`: claim-level verdicts, from which faithfulness,
  answer relevance, context precision (average precision) and context recall
  are computed deterministically. It lists unsupported claims and flags prompt
  injection in retrieved passages.
- `Judge.evaluate_agent()`: framework-agnostic `AgentTrace` with
  deterministic checks (unknown tools, missing arguments, malformed or failed
  calls, repeats, step budget, expected tools, missing answer), plus a judged
  grade on new agent criteria presets.
- `llm_judge.reliability`: `measure_consistency()` (agreement rate, spread,
  bootstrap CI), `judge_agreement()` across stored runs, `cohen_kappa()`, and
  tie-aware `spearman()`.
- The mock judge understands RAG prompts, so everything works offline.
- CLI: `rag`, `agent`, `consistency`, `experiments agreement`.
- API: `POST /evaluate/rag`, `/evaluate/agent`, `/analysis/consistency`
  (capped at 10 samples), and `GET /runs/agreement`.
- Dashboard pages: RAG evaluation, Agent evaluation, Reliability.

### Changed
- mypy is pinned to 2.4.x. Its inference changes between versions, which made
  local and CI results disagree.
- The dashboard handles `None` from select boxes, which newer Streamlit types
  allow.

### Verified live
- RAG and agent prompts were run against Groq `openai/gpt-oss-120b` with
  schema-valid results.

## [1.7.0] - Included in 2.0.0

Phase 7 of the platform roadmap: the dashboard and public demo mode.

### Added
- Multi-page Streamlit dashboard: Overview, Playground (all four evaluation
  modes, with example loaders), Datasets (upload, validate, evaluate,
  download), Benchmarks, Experiments (run comparison with verdict, confidence
  interval and per-row changes), and About.
- A sidebar to choose the live or offline mock judge, with every result
  badged by provider. Mock results are always labelled as not coming from an
  LLM.
- Themed Plotly charts. The palette passes the colorblind and contrast checks
  in both light and dark modes, and every chart has a table view.
- Public demo mode (`JUDGE_DEMO_MODE`): per-session and daily live-call
  budgets, input, row, candidate and upload caps, and session-only storage.
- `QuotaProvider` and `CallBudget`: enforce call budgets on any provider,
  counting retries and bias runs, and refusing with a non-retryable
  `QuotaExceededError`.
- `DEPLOYMENT.md` (free Streamlit Community Cloud steps, secrets, smoke
  tests), `.streamlit/config.toml` and `.streamlit/secrets.toml.example`.

### Changed
- `app.py` is now a navigation shell; the pages live in `dashboard/`.
- The `ui` extra adds Plotly and requires Streamlit 1.50 or later. mypy now
  also checks the dashboard.

## [1.6.0] - Included in 2.0.0

Phase 6 of the platform roadmap: REST API.

### Added
- `llm_judge.api` (FastAPI, `[api]` extra) and `llm-judge serve`, which
  binds to localhost by default and warns when exposed without API keys.
- Versioned `/api/v1` endpoints for pairwise, pointwise, reference and
  ranking evaluation, synchronous batches, background dataset jobs, dataset
  validation, benchmarks, experiments and run comparison, providers,
  criteria, status and statistics. OpenAPI docs are at `/docs`.
- Background jobs: a bounded queue, cancellation, `Idempotency-Key` replay
  with conflict detection, paginated rows, and optional experiment recording.
- Security and resilience:
    - optional API keys (constant-time comparison);
    - admin routes disabled unless `JUDGE_API_ADMIN_KEY` is set;
    - per-client token-bucket rate limiting;
    - an ASGI request-size limit that also covers chunked bodies;
    - a concurrency cap that sheds load with 503.
- Operations: one JSON error envelope with request ids, and structured JSON
  access logs (no bodies).
- `[all]` extra; `make serve`; `JUDGE_API_*` settings.

### Fixed
- Queued jobs are marked cancelled on shutdown instead of staying "queued".

## [1.5.0] - Included in 2.0.0

Phase 5 of the platform roadmap: experiment tracking.

### Added
- `llm_judge.experiments.ExperimentStore`: a SQLite store (standard library,
  no server) for experiments, runs and per-row results, with reproducibility
  metadata. Raw inputs are stored only as hashes.
- `compare_runs()`: rows paired by id, a mean paired difference with a seeded
  bootstrap (or normal-approximation) 95% CI, a regression/improvement
  verdict with a minimum effect size, the most-changed rows, winner flips for
  pairwise runs, per-criterion deltas, and comparability warnings.
- CLI: `--experiment`, `--run-name` and `--db` on `batch` and `benchmark`;
  `experiments list|runs|show|compare|export|delete`;
  `compare --fail-on-regression` for CI gates.
- Setting `JUDGE_DB_PATH`.

### Deferred
- A Supabase/PostgreSQL storage adapter. The store has a narrow interface so
  one can be added, but it can't be verified in this project's CI, so it isn't
  shipped untested.

## [1.4.0] - Included in 2.0.0

Phase 4 of the platform roadmap: datasets, resumable batches and benchmarks.

### Added
- `llm_judge.datasets`: CSV, JSON, JSONL and YAML (`[yaml]` extra) readers
  with byte and row limits; typed pairwise, pointwise and reference records
  with column aliases; validation reports (missing values, duplicate ids and
  content, unknown columns, oversized fields, preview); content fingerprints
  for dataset versioning; reproducible sampling and splitting.
- `DatasetRunner`: bounded-concurrency evaluation with an append-only JSONL
  checkpoint, graceful Ctrl+C, and safe resume (it refuses changed records and
  retries failed rows).
- `summarize()`: winners and per-model win rates (pairwise), and mean scores
  per model, mean token F1 and the unsupported-claims rate (graded).
- Six original synthetic sample datasets: general QA, code generation,
  summarization, RAG, instruction following, safety.
- Criteria presets: Instruction Following, Safety.
- CLI: `datasets validate|samples|export` and `benchmark`.
- Settings: `JUDGE_MAX_DATASET_BYTES`, `JUDGE_MAX_DATASET_ROWS`.

### Changed
- `llm-judge batch` accepts all three dataset kinds and every format. It
  checkpoints by default, resumes with `--resume`, supports `--sample`,
  `--limit` and `--skip-invalid`, prints a summary, and exits with 130 when
  interrupted. Existing flags and the pairwise CSV columns are unchanged (two
  model columns were added).
- ruff is pinned to 0.17.x so local and CI formatting agree.

## [1.3.0] - Included in 2.0.0

Phase 3 of the platform roadmap: multi-provider architecture.

### Added
- `MockProvider`: an offline, deterministic heuristic judge (not an LLM) for
  demos, tests and keyless use. Every explanation is labelled as mock output.
- `OllamaProvider`: free local inference through Ollama's native API, with
  actionable errors for a stopped server or a model that isn't pulled.
- `OpenAICompatibleProvider`: any `/chat/completions` endpoint, configured via
  prefixed `JUDGE_OPENAI_*` settings so an unrelated paid key is never used.
- Provider registry (`build_provider`, `register_provider`, `provider_names`)
  with plugin discovery through the `llm_judge.providers` entry-point group.
- Provider health checks that run no inference, and thread-safe per-provider
  usage counters (requests and tokens, where the backend reports them).
- CLI: global `--provider` flag, plus `providers`, `health` and `version` commands.
- Settings: `JUDGE_PROVIDER`, `JUDGE_OLLAMA_*`, `JUDGE_OPENAI_*`.

### Fixed (found by live testing against Groq)
- The default Groq model `llama-3.3-70b-versatile` has been retired by Groq;
  the default is now `openai/gpt-oss-120b`. A retired or unknown model now
  produces an actionable error pointing at `GROQ_MODEL` and `llm-judge health`.
- The CLI no longer crashes when a judge's reply contains characters the
  console can't encode (e.g. U+202F on Windows cp1252). `--json` output stays
  lossless by escaping non-ASCII on non-UTF-8 streams.

### Changed
- `Judge()` builds its provider from `JUDGE_PROVIDER` (default `groq`, as before).
- API keys are excluded from the `Settings` repr.
- The missing-key error suggests `--provider mock`.
- `httpx` is now an explicit dependency. It was already installed via `groq`.

## [1.2.0] - Included in 2.0.0

Phase 2 of the platform roadmap: new evaluation modes. Result schema "1.2"
adds new result types; existing pairwise results are unchanged.

### Added
- `Judge.evaluate_pointwise()`: grade a single output on weighted,
  scale-normalised criteria, with improvement feedback.
- `Judge.evaluate_reference()`: grade an output against an expected answer.
  Results list `missing_information` and `unsupported_claims` (hallucination
  indicators, which also raise an `unsupported_claims` warning) and include
  deterministic `reference_metrics` (exact match, token F1).
- Reference criteria presets: Correctness, Completeness, Factual Consistency.
- `Judge.rank()`: multi-candidate leaderboards. The `round_robin` strategy
  plays every pair with alternating presentation order; the `pointwise`
  strategy grades each candidate independently. Competition ranking handles
  ties, and individual comparison failures are isolated.
- CLI: `llm-judge grade` (with `--reference`) and `llm-judge rank`
  (`--candidates-file`, `--strategy`). `list-criteria` shows the reference presets.
- Setting `JUDGE_MAX_CANDIDATES`.

## [1.1.0] - Included in 2.0.0

Phase 1 of the platform roadmap: core reliability hardening. All changes are
backwards compatible. Existing calls, CLI commands and result fields keep
working, and new result fields are additive (`schema_version` "1.1").

### Added
- Criterion `weight`, plus `overall_score_a` and `overall_score_b`: weighted
  means of scale-normalised (0-1) scores. CLI `--weights`; weight inputs in the UI.
- Typed `warnings` on every result: `possible_prompt_injection`,
  `possible_verbosity_bias`, `self_preference_risk`, `position_inconsistent`,
  `score_out_of_range`, `input_truncated`.
- Judge and candidate metadata (`metadata.judge`, `metadata.candidates`), with
  `candidate_a_model` and `candidate_b_model` arguments, CLI `--model-a` and
  `--model-b`, and optional batch `model_a` and `model_b` columns.
- Repair retries for malformed or schema-violating replies
  (`JUDGE_MAX_PARSE_RETRIES`).
- `schema_version` on results; `PROMPT_VERSION` recorded in metadata.
- Settings: `JUDGE_PARALLEL_BIAS_RUNS`, `JUDGE_TIE_MARGIN`,
  `JUDGE_VERBOSITY_RATIO`, `JUDGE_MAX_CRITERIA`, `JUDGE_MAX_PARSE_RETRIES`.
- Property-based tests (Hypothesis), Streamlit smoke tests, `ruff format`
  check, Python 3.13 in CI, and a `pip-audit` dependency scan.

### Changed
- The system prompt shows the output shape with placeholders instead of
  example values that could anchor the judge.
- The task and outputs are wrapped in boundary markers that carry a random
  per-request token, and the judge is told to treat them as untrusted data.
- Returned criteria must match the requested criteria exactly
  (case-insensitive). Missing, extra or duplicate entries are rejected instead
  of being accepted or clamped to 0-100.
- The overall winner is now decided on weighted, scale-normalised scores. On
  the default 1-10 scale the tie behaviour is unchanged: whole-point gaps pick
  a winner and half-point gaps tie.
- Bias-mitigation runs execute concurrently. Merged explanations and comments
  come from the ordering that agrees with the averaged verdict, with "Output
  A/B" references relabelled for the swapped run.
- JSON recovery uses a real JSON decoder instead of first-`{`-to-last-`}`
  slicing. Non-finite scores are rejected.
- The package version is defined once (`llm_judge.__version__`).

## [1.0.0] - 2026-07-04

First production-ready release. The project was rebuilt from a small collection
of scripts into an installable, tested, and documented framework.

### Added
- Installable `llm_judge` package (src layout) exposing a stable public API,
  shipped with a `py.typed` marker (PEP 561).
- `Judge` engine with:
    - strict, Pydantic-validated JSON output (provider JSON mode),
    - **position-bias mitigation** (judge both A/B orders and average),
    - score clamping and winner reconciliation for internally consistent results,
    - automatic retries with exponential backoff for transient provider errors.
- Pluggable provider layer (`LLMProvider` protocol) with a Groq implementation.
- Multi-criteria scoring and six built-in criteria presets.
- Concurrent batch evaluation (`llm-judge batch`) for CSV/JSONL datasets, with
  per-row failure isolation.
- `llm-judge` command-line interface (`evaluate`, `batch`, `list-criteria`).
- Streamlit UI rebuilt as a thin layer over the library, with multi-criteria
  selection, bias toggle, and JSON download.
- Typed configuration via `pydantic-settings` (no import-time crash).
- Test suite: 59 offline unit tests (~97% coverage), plus `ruff` and `mypy`.
- GitHub Actions CI across Python 3.10–3.12; `Makefile`; `MIT` license.

### Changed
- Configuration no longer raises at import time; API-key validation is lazy.
- Groq client is created per `Judge` instance instead of at module import.

### Removed
- Legacy flat modules (`config.py`, `judge.py`, `prompts.py`) superseded by the
  package.

[Unreleased]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.10.2...HEAD
[2.10.2]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.10.1...v2.10.2
[2.10.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.10.0...v2.10.1
[2.10.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.9.1...v2.10.0
[2.9.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.9.0...v2.9.1
[2.9.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.8.0...v2.9.0
[2.8.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.6.4...v2.7.0
[2.6.4]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.6.3...v2.6.4
[2.6.3]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.6.2...v2.6.3
[2.6.2]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.6.1...v2.6.2
[2.6.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.5.2...v2.6.0
[2.5.2]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.5.1...v2.5.2
[2.5.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.4.1...v2.5.0
[2.4.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/syed-waleed-ahmed/LLM-as-Judge/releases/tag/v2.0.0
