# Team guide

For anyone who uses macroforecast, and for whoever looks after it. The README explains the methods; this page
covers setting it up, using it day to day, and what to do when something goes wrong.

`main` is the **light version**: one target or a system of related targets, always from a literature master file,
with screen-first and Elastic Net selection. Panels of several banks, the run trace and the Bayesian, factors and
stable-first approaches are on the `full` branch (`git checkout full`).

## 1. First time on a computer (10 minutes)

```bash
git clone https://github.com/wuxiaokai-hk/macroforecast.git
cd macroforecast
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements-lock.txt
python tools/doctor.py            # checks Python, packages, folders and the example config
```

`doctor.py` ends with **Ready to run** or a short list of things to fix, each with the command that fixes it.
Use Python 3.10 to 3.14 (3.9 works too; tested on each). `requirements-lock.txt` holds the exact versions the project was tested with. Prefer it
to `requirements.txt` (which allows newer versions) unless you have a reason.

## 2. Everyday use

```bash
streamlit run app.py              # the app: upload data and the master, choose single / system, run, download results
```

Or from the command line, with a config made in the app or copied from `config/`:

| What | Command |
|---|---|
| One target | `python run_pipeline.py --config config/<name>.yaml` then `python run_oos.py --config ...` |
| Several targets in one file | `python run_targets.py --config ... --all` |
| Related targets together | `python run_system.py --config config/<name>_system.yaml` |
| Check a config and its data | `python tools/check_config.py --config ...` (seconds) |
| Look at or build a master | `python tools/literature_master.py list|split|build|merge ...` |

**Every run needs a literature master** (`literature.master` in a config, `system.master` for a system, the master
upload in the app). It holds your target and macro names, each macro series' metadata and expected signs, and each
target's literature. Start from `config/literature_master_example.xlsx`; when your data use other names, fill
`your_name` in its `target_names` and `macro_names` sheets.

Results go to `outputs/<run name>/`. Each run also lists, at the end of its log, any **steps it skipped**: a
model, a chart or a report that failed. The rest of the run is complete, and the list is also saved as
`outputs/<run name>/problems.csv`.

## 3. Your data: what is handled for you

Real files are messy. These are read correctly, and each fix is noted in the log:

- **Numbers saved as text:** `1,234.5`, `$1,200`, `CAD 1,200`, `2.5%`, `(120)` and `120-` (negative), `1'234.5`
  (Swiss), `1 234,5` and `1.234,5` (French, German), `1.2E+05`, `150.2M` / `3.1bn` / `12K`, and `n/a`, `-`,
  `#N/A`, `#DIV/0!` or blank (missing).
- **Dates in many forms:** `2020Q1`, `2020-Q1`, `Q1 2020`, `1Q2020`, `2020:1`, `2020.1`, `Q1 20`, `1Q20`, `T1 2020`,
  `2020-03-31`, `31/03/2020`, `31.03.2020`, `03/31/2020`, `Mar 2020`, `Mar-20`, `2020-03`, `20200331`, Excel dates.
  Two-digit years: 00-68 are the 2000s, 69-99 the 1900s. Day-first or month-first is worked out from the file.
  Rows without a readable date (footnotes, notes, a totals row, blank rows) are left out.
- **CSV variants:** comma, semicolon (European, with decimal commas), tab or `|` separated; UTF-8, UTF-16 (Excel's
  "Unicode text") or Windows encodings; title lines above the header. Excel files (`.xlsx`) work too, also with
  title rows above the header or a cover sheet before the data, and a workbook saved with a `.csv` name.
- **Rows:** in any order; a quarter that appears twice (the last row is used); monthly rows (the last month of
  each quarter); empty rows laid out for future quarters; quarters missing inside the history (filled by
  interpolation, and said).
- **Scenario files:** files that hold only the forecast quarters (the history comes from the base scenario);
  columns in another order or with other capitals; a series missing from one scenario (the base scenario's path
  is used, and said); empty cells in the forecast quarters (interpolated, or held at the last value).
- **The master workbook as people edit it:** blank rows, rows listed twice, extra columns, text around the
  names, signs typed as `+` / `-` / `positive` / `negative`, sheet names in other capitals.
- **Column names** that differ only in capitals or spaces from the config.
- **Gaps and different start dates:**
  - A target that starts late, has gaps, or hasn't reported the latest quarter yet is handled.
  - Macro series that start late are left out where they have no data.
  - Leading zeros (before a product existed) are dropped.
- **Dates in the config that don't fit the data** (a config made for other data): they're moved to fit, and the
  log says which and why (`sample.fit_dates: false` to stop instead).
- **Many zeros, rates between 0 and 100%:** models made for them are added (see the README).

The run **stops before starting**, with a plain list of what to fix, when:
- the history is too short (fewer than about 6 years of usable quarters);
- most of the target is missing;
- the date column holds no dates;
- a file or column can't be found (the message suggests the closest names);
- the dates are years only (annual data, or the quarter in a separate column), or run across the top of the
  sheet (one column per quarter).

**Where paths point.** In a config in the project's `config/` folder (what the app writes), relative paths start
from the project folder. In a config kept in your own folder, they start from that folder, and the outputs and
cache go there too. A folder you cannot write to (a shared drive) stops the run with a plain message; a cache
folder you cannot write to only turns the cache off.

**Implausible scenario paths.** A model can explode under a scenario far from the history: a rate pushed to 0% or
100%, a balance that vanishes or grows fivefold. Such paths are kept but marked (`implausible` in
`comparison/6_scenario_forecasts.csv`, listed in `comparison/16_implausible_paths.csv`), and the log warns,
loudly when the recommended model is one of them.

It **warns** about likely data errors: one negative value in a balance, a target that never changes, ratios that
suggest two targets are in different units.

## 4. When something goes wrong

A run that has to stop ends with a block like this, never with a raw Python error:

```
RUN STOPPED
  What happened: the column 'Mortgage Balnce' (data.bank.target_column) is not in bank.csv; did you mean 'Mortgage Balance'?
  What to do:    The message says what to change. ...
  Details for the maintainer: outputs/last_error.txt
```

The app shows the same message. In order:

1. Do what the message says. The most common causes:

   | Message | Usual fix |
   |---|---|
   | file not found | check the path in the config, or upload the file again |
   | could not be read or written | close the file in Excel, then run again |
   | typing mistake (line N) | fix that line of the config, or make the config again in the app |
   | encoding | save the CSV again as "CSV UTF-8", or as .xlsx |
   | package missing | `pip install -r requirements-lock.txt` |

2. `python tools/check_config.py --config <your config>` lists every problem with the config and its data.
3. `python tools/doctor.py --tests` checks the computer and runs the quick tests.
4. Still stuck: send `outputs/last_error.txt` (and the log) to the maintainer. To see the raw error yourself,
   run with `MF_DEBUG=1` set in your environment.

## 5. For the maintainer

**Tests**: run them after every change, before pushing.

```bash
python -m pytest tests -q                 # quick: one test per bug found so far (seconds)
python -m pytest tests -q --messy         # + every end-to-end case on messy data and every stress case (~30 min)
python tests/messy/run_cases.py           # the end-to-end cases with a summary table (--oos: with the OOS test)
python tests/messy/stress.py              # broken input files, one way per case
```

Deeper checks, before a release or after a big change (each runs for 10-60 minutes):

```bash
python tests/messy/faults.py              # makes each step fail on purpose; the run must still finish
python tests/messy/fuzz.py                # 50 random data files, settings and broken masters
python tests/messy/fuzz_system.py         # random systems: 2-4 targets, links, ratios, identities
python tests/messy/entry_points.py        # the Python API, Forecaster, command line, tools, reruns, cache
python tests/messy/app_flow.py            # the app's single, system and existing-config flows
python tests/messy/layouts.py             # 54 ways to save the target file (seconds each)
python tests/messy/inputs.py              # 28 edited scenario files and master workbooks
python tests/messy/workflow.py            # edit and rerun (the cache), Ctrl+C, two runs at once, your own folder
python tests/messy/invariants.py          # same data in other units / order / dates: the same forecasts
```

Each prints one line per case and ends with "N of N passed". "ok" means the run finished, or stopped with a plain
message that is right for that input (for example "dlog with zeros: use diff"). A FAIL names the case; its log is
in `tests/messy/logs/`.

- `tests/messy/make_data.py` builds a realistic user's data. The master names differ from the data, and the user
  has added targets and series. The data has gaps, late starts, zeros, rates and mismatched units.
- `tests/messy/stress.py` breaks the bank file in 18 ways. Each case must finish, or stop with a plain message.
  Where the values are known, they must be read exactly.
- `MF_FAIL="chart:,model: AR(1) benchmark"` makes the named steps fail on purpose, to check that a run survives
  them.
- GitHub runs the quick tests on every push. Every Monday it runs everything with the locked and with the newest
  package versions (`.github/workflows/tests.yml`). A red badge on Monday with the newest versions only means a
  new package release changed something. Fix it, or stay on the lock.

**When real data breaks something**, add a case before fixing it, so the bug can't return. A stress case is a few
lines in `tests/messy/stress.py`; a quick test goes in `tests/test_regressions.py`.

**Rules the code follows** (please keep them):
- Steps a result can do without (one model, a chart, a report, the story, saving) run through
  `src/utils/safe.py`, either `safe.step(name, fn, log)` or `with safe.section(name, log):`. A failure is
  skipped, logged with file and line, and listed at the end.
- Steps without which there is no result (reading the data) are not guarded. They stop the run through
  `safe.main`, which explains the error in plain words. Add new common errors to `safe.explain`.
- Data is never changed silently: every fix of the input (a moved date, a dropped row, a corrected name) is
  logged.
- Each script's last lines are `safe.main(main, "<script>")`.

**Updating package versions:**
1. In a fresh environment, run `pip install -U -r requirements.txt`.
2. Run the full tests (`--messy`).
3. If they pass, write the new versions into `requirements-lock.txt`.

**Where things are:**

| Part | Where |
|---|---|
| reading files, dates, numbers | `src/utils/io.py` (`read_table`, `parse_quarters`, `to_number`) |
| pre-run check, fitting dates | `src/utils/preflight.py` |
| keeping runs going, plain errors | `src/utils/safe.py` |
| target forms (dlog, diff, probit, logit) | `src/utils/target.py` |
| models | `src/models/` (built in `zoo.py`) |
| systems | `src/system/` |
| the literature master | `src/utils/master.py`, `tools/literature_master.py` |
| health check | `tools/doctor.py` |

The function reference (`docs/reference.html`) is rebuilt automatically when the code changes.
