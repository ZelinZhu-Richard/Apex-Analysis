# S1: Strategy Language (replacing arbitrary code execution)

## Summary

The public Streamlit app let any visitor run arbitrary Python on the server:

* **Custom Python Code** mode passed the text area straight to
  `exec(code_str, globals(), local_scope)`. That gave full access to the app's
  globals (database path, `sqlite3`, `bcrypt`, every imported module), the file
  system, the network and the process environment.
* **PineScript (Beta)** mode turned user text into Python source with regexes
  (`src.replace('close', "df['Close']")` inside an f-string) and then ran it
  through the same `exec`. Input such as
  `x = sma(__import__('os').system('id'), 20)` became executable Python.

Both paths are deleted. There is no flag, environment variable or admin role
that brings them back. User strategies are now written in a small restricted
language (`src/strategy_lang/`). It is parsed by hand-written code, type-checked,
compiled to a fixed set of pandas operations and evaluated under hard limits.
PineScript is translated *into* that language and is never executed as Python.

**Where the guarantee comes from.** User text cannot reach Python objects.
The security boundary is the language itself:

* the grammar has no strings, attributes, indexing, imports or user-defined
  functions;
* the AST is typed and frozen, and the compiler only produces ops from a
  closed set;
* the evaluator dispatches each op kind to a fixed pandas/numpy call.

The checker below does not provide this guarantee.

**`tools/check_no_dynamic_exec.py` is a regression tripwire, not a proof.**
It runs in CI and in the test suite over every tracked or untracked,
non-ignored `.py` file outside `tests/` and `tools/`. It parses each file with
`ast` and flags the following *direct spellings and listed indirect forms*:

* the forbidden identifiers `exec`, `eval`, `compile`, `__import__`,
  `breakpoint`, `__builtins__`, `__globals__`, `__code__`, `__dict__`,
  `__subclasses__`, `__bases__` and `__mro__`, wherever they appear:
  names, attributes, def/class/argument names, and identifier-like string
  constants, including folded `'ex' + 'ec'`, `''.join(...)` and f-strings;
* reflection: `getattr`/`setattr`/`delattr` with a non-literal attribute name,
  `globals()`/`vars()`/`locals()`, and `sys.modules`;
* expression evaluators: `.eval`, `.query`, `numexpr`, and the
  `types.FunctionType`/`CodeType` constructors;
* imports of `builtins`, `importlib`, `runpy`, `code`, `codeop`, `pdb`,
  `timeit`, `trace`, `pkgutil`, `numexpr`, `marshal` and `ctypes`;
* `pickle.*`, `subprocess.*` and `os.system`/`popen`/`exec*`/`spawn*`, when
  spelled through the module's own name (`pickle.loads`, `os.system`, or
  `from os import system`), except at the pinned file:function sites in its
  `ALLOWLIST`. Each entry has an occurrence budget. A use of these spellings
  in an unlisted function or file fails, and so does an extra occurrence in a
  listed function or an entry that is no longer used. The budget counts
  occurrences, not arguments.

Its 76-case bypass corpus (`tests/test_no_dynamic_exec.py`) contains every
form above and checks that each one is flagged.

**Known NOT covered** (these spellings pass the checker today):

* Module aliases: `import os as o; o.system(...)`, `f = os; f.system(...)`,
  reaching a module through another one (`shutil.os`, `pathlib.os`), and the
  `posix` module.
* Literal-string reflection with names that are not on the forbidden list,
  e.g. `getattr(obj, 'query')`, `getattr(os, 'system')`,
  `getattr(types, 'FunctionType')`.
* Pickle-equivalent deserializers: `_pickle`, `pd.read_pickle`,
  `joblib.load`, `yaml.load` with an unsafe Loader or `yaml.unsafe_load`,
  `np.load(allow_pickle=True)`, `dill`, `cloudpickle`, `shelve`.
* Other evaluators: `sympy.sympify`, `cProfile.run`, `bdb`, `doctest`.
* Frame and introspection paths: `__self__`, `f_globals`, `sys._getframe`,
  `operator.attrgetter`.
* Content changes at a pinned site. The budget counts occurrences, so changing
  the arguments of an allowlisted `os.system(...)` or `pickle.load(...)` call
  is not detected.

Code review is still required for these. The checker is only a tripwire
against regressions.

## Threat model

**Attacker:** any anonymous or signed-up visitor of the public app who can type
into the strategy or PineScript text areas or the ticker fields.

**Assets:** server code execution, files (user database, reports, cache),
secrets in the process environment, availability of the shared process.

**In scope and mitigated**

| Threat | Mitigation |
|---|---|
| Arbitrary code execution through strategy text | The language has no strings, attributes, indexing, imports, lambdas or user-defined functions. Only 15 whitelisted functions exist, and each maps to a fixed pandas expression. The removed `exec` path is kept out by the AST tripwire (see above). |
| Code injection through PineScript | The translator emits strategy-language text rebuilt from validated tokens. Anything outside the subset raises `UnsupportedPine` with its line number. The output is then compiled under the normal limits. |
| Parser or interpreter tricks (deep nesting, Python recursion limit, huge literals) | Depth counter (`MAX_DEPTH`) in the parser. The compiler and evaluator are iterative. Numeric literals are matched by a strict regex and range-checked. |
| CPU or memory exhaustion | Limits on source size, tokens, AST nodes, lets, calls, windows and bars, plus a `ops x bars` cost bound that is checked before any computation. The worst allowed case runs in tens of milliseconds. |
| Unicode look-alikes and invisible characters | Only ASCII is accepted. The error names the code point (for example `U+0441 CYRILLIC SMALL LETTER ES`) and gives the ASCII twin when there is one. |
| Information leaks through errors | Every user-facing failure is a `StrategyError` with a one-line message and line/column. User text is quoted through `errors.snippet`: at most 20 characters per quoted snippet and at most two snippets per message. Unexpected exceptions are logged server-side and the UI shows a generic message. No tracebacks reach the UI. |
| Path traversal through ticker symbols (`..`, `../x`, `/etc`) in report cleanup | `validate_ticker` plus a resolved-path containment check in `get_company_dir`. Validation also happens at the CLI loop, the analysis pipeline and every Streamlit ticker input. |

**Out of scope:** authentication/session security, the SQLite user store, the
pickle-based caches, dependency supply chain, and rate limiting (see the last
section).

## Grammar

Newlines are ordinary whitespace and `#` starts a comment to the end of the
line. `\r\n` and a lone `\r` both count as line breaks, so a comment always ends
at a visible line break. Source must be ASCII.

```
program    := statement+                      -- at least one entry/exit rule
statement  := 'let' IDENT '=' expr
            | ('entry' | 'exit') 'when' expr
expr       := or_expr
or_expr    := and_expr ('or' and_expr)*
and_expr   := not_expr ('and' not_expr)*
not_expr   := 'not' not_expr | comparison
comparison := additive (CMP additive)?        -- CMP: < <= > >= == !=  (no chaining)
additive   := term (('+' | '-') term)*
term       := unary (('*' | '/') unary)*
unary      := '-' unary | primary
primary    := NUMBER | FIELD | IDENT | CALL | '(' expr ')'
FIELD      := open | high | low | close | volume
IDENT      := [A-Za-z_][A-Za-z0-9_]*          -- must be defined earlier by 'let'
NUMBER     := [0-9]+ ('.' [0-9]+)? ([eE] [+-]? [0-9]+)?
CALL       := FUNCTION '(' [expr (',' expr)*] ')'
```

Keywords: `let entry exit when and or not`. A `let` cannot redefine a field, a
function or an earlier `let`, and it can only refer to names defined above it,
so there are no cycles.

### Types and functions

There are two types: **number series** and **condition** (boolean series). Rules
need a condition, arithmetic needs numbers, and `and`/`or`/`not` need
conditions. Window arguments (`n`, `fast`, `slow`, `signal`) must be
whole-number literals written directly in the call. `k` must be a numeric
literal.

| Function | Result | Formula (same as the built-in strategies) |
|---|---|---|
| `sma(x, n)` | number | `x.rolling(n).mean()` (first `n-1` bars NaN) |
| `ema(x, n)` | number | `x.ewm(span=n, adjust=False).mean()` (no warm-up NaNs) |
| `rsi(x, n)` | number | `calc_rsi` from `src/strategies.py`: simple rolling means of gains/losses, **not** Wilder's smoothing |
| `atr(n)` | number | ATR from `src/technical_analysis.calculate_volatility`: true range, `rolling(n, min_periods=1).mean()`. Bar 0 is NaN (no previous close). From bar 1 it averages the available true ranges, so the first `n-1` values average fewer than `n` bars rather than being NaN |
| `highest(x, n)` / `lowest(x, n)` | number | `x.rolling(n).max()` / `.min()` |
| `shift(x, n)` | number | `x.shift(n)` |
| `macd_line(x, fast, slow)` | number | `ema(x, fast) - ema(x, slow)` (no warm-up NaNs, like `ema`) |
| `macd_signal(x, fast, slow, signal)` | number | `ema(macd_line, signal)` |
| `macd_hist(x, fast, slow, signal)` | number | `macd_line - macd_signal` |
| `bbands_upper / _mid / _lower(x, n, k)` | number | `ma ± (x.rolling(n).std() * k)` using the **sample** standard deviation (ddof=1), `mid = ma` |
| `crossover(a, b)` | condition | `(a > b) & (a.shift(1) <= b.shift(1))` |
| `crossunder(a, b)` | condition | `(a < b) & (a.shift(1) >= b.shift(1))` |

MACD design choice: three separate functions (`macd_line`, `macd_signal`,
`macd_hist`) rather than one `macd(...)` with selectors. Each is an ordinary
numeric function, so the type checker needs no special cases.

## Semantics

* The output is a `pd.Series` of `int64` on the data's index: 0 by default, 1
  where any `entry` rule is true and -1 where any `exit` rule is true. Exit wins
  when both are true, matching the built-ins' assignment order. Statement order
  does not matter.
* Several `entry` rules are OR'd, and so are several `exit` rules.
* Price fields are converted to float64 when loaded, so integer columns (for
  example an int64 or uint64 `Volume`) never wrap around in arithmetic.
* Conditions are three-valued. Each boolean value carries a *known* mask. A
  comparison (including `!=`) is **unknown** where an operand is NaN, for
  example during an indicator's warm-up. `crossover(a, b)` and
  `crossunder(a, b)` compare the current and the previous bar, so they are
  unknown (and never fire) where `a` or `b` is NaN on either the current or
  the previous bar. This includes the first bar, and the first bar after any
  NaN. `not` keeps unknown as
  unknown. `and`/`or` follow **Kleene logic**: `false and unknown = false`,
  `true or unknown = true`, otherwise unknown propagates. A rule fires only
  where its condition is *known true*, so an unknown condition gives signal 0.
  For example, `not (close < sma(close, 5))` is 0 on the first 4 bars.
* The result of `+`, `-`, `*` and `/` is never `inf`: any non-finite result
  (division by zero, `0/0`, overflow, or arithmetic on an infinite input)
  becomes NaN, and these operators never raise. This applies to arithmetic
  results only. `inf` can still arrive through an input field or an indicator
  output (for example `sma` of a column that contains `inf`). Such a value is
  not NaN, so it counts as *known* and compares normally (`inf > 2` is true).
* `let` names are inlined. Identical subexpressions are merged, so each
  distinct computation runs once.
* Evaluation runs the compiled DAG in topological order with a simple loop. No
  step recurses over the expression.

Equivalence: language versions of all 23 built-in strategies reproduce
`get_strategy_signals` bit-for-bit on 3 seeded datasets with flat stretches,
price gaps and calendar gaps (`tests/strategy_lang/test_golden_equivalence.py`).
Seven built-in names (CCI x2, OBV, MFI, Inside Bar, Three White Soldiers, ATR
Breakout) are not implemented by `get_strategy_signals` and fall back to the
close-vs-SMA20 rule. Their equivalent is that same fallback rule.

## Limits

All limits are in `src/strategy_lang/limits.py`. They are inclusive: the limit
value itself is accepted and one more is rejected with `LimitExceeded`.

| Constant | Value | Enforced in | Tests (boundary / boundary + 1) |
|---|---|---|---|
| `MAX_SOURCE_CHARS` | 4000 | lexer, Pine translator | `test_max_source_chars_boundary` / `_plus_one`, `test_pine_source_length_limit` |
| `MAX_TOKENS` | 1200 | lexer | `test_max_tokens_boundary` / `_plus_one` |
| `MAX_IDENT_LEN` | 32 | lexer | `test_max_ident_len_boundary` / `_plus_one` |
| `MAX_NUMBER_CHARS` | 32 | lexer | `test_max_number_chars_boundary` / `_plus_one` |
| `MAX_NUMERIC_LITERAL` | 1e9 (absolute value, must be finite) | lexer | `test_max_numeric_literal_boundary` / `_plus_one` |
| `MAX_AST_NODES` | 300 expression nodes | parser | `test_max_ast_nodes_boundary` / `_plus_one` |
| `MAX_DEPTH` | 20 (parentheses, call argument lists, unary `-`, `not`) | parser | `test_max_depth_boundary` / `_plus_one`, `test_max_depth_boundary_and_plus_one[parens,not,minus,calls]` |
| `MAX_LETS` | 32 | parser | `test_max_lets_boundary` / `_plus_one` |
| `MAX_INDICATOR_CALLS` | 24 function calls (counted before deduplication) | parser | `test_max_indicator_calls_boundary` / `_plus_one` |
| `MIN_WINDOW` / `MAX_WINDOW` | 1 / 1000 | compiler | `test_max_window_boundary` / `_plus_one`, `test_window_limit_applies_to_every_window_argument` |
| `MAX_BARS` | 50 000 | evaluator | `test_max_bars_boundary` / `_plus_one` |
| `MAX_COST` | 5 000 000 = compiled ops x bars, checked before evaluation | evaluator | `test_max_cost_boundary` / `_plus_one`, `test_cost_is_checked_before_any_computation` |

All the tests above are in `tests/strategy_lang/test_limits.py`, except
`test_pine_source_length_limit`, which is in `test_pine.py`.

## Errors

`StrategyError` is the base class. User text quoted in a message is limited to
at most 20 characters per quoted snippet and at most two snippets per message. It has `message`, `line` and `column`, and
`str(err)` gives `"<Kind> at line L, column C: message"`.

* `LexError`: a character or token that is not in the language.
* `ParseError`: grammar errors, unknown names or functions, redefinitions, a
  missing rule.
* `TypeError_`: number/condition mismatch, wrong arity, a non-literal or
  non-integer window.
* `LimitExceeded`: any limit in the table above.
* `DataError`: missing or non-numeric price columns.
* `UnsupportedPine`: PineScript outside the supported subset.

Binary nodes (comparisons, arithmetic, `and`/`or`) report the column of their
operator.

## PineScript subset

The translator accepts the following, one construct per line:

* comments and `//@version=N`;
* one `study(...)`, `strategy(...)` or `indicator(...)` header whose arguments
  are literals or `key=value` pairs (the header is dropped);
* `name = expression` assignments using `sma`, `ema`, `rsi`, `crossover`,
  `crossunder` (with or without `ta.`), fields, numbers, earlier names,
  arithmetic, comparisons and `and`/`or`/`not`.

Assignments to `long`/`buy`/`longCondition`-style names also emit `entry when`,
and `short`/`sell`/`shortCondition`-style names also emit `exit when`. The
backtester is long-only, so a Pine short condition *closes* the position and
never opens a short. The UI shows the translated program, and error line
numbers after translation refer to that program.

Differences from TradingView that the UI discloses:

* `rsi` is the simple-rolling-mean RSI of the built-ins, not Wilder's RSI.
* `/` is always floating-point division. TradingView can truncate division of
  integers.
* `not` has *lower* precedence than comparisons here (`not a > b` is
  `not (a > b)`). In TradingView `not` is a high-precedence unary operator, so
  the same text can parse differently. Use parentheses.
* `ema` (and therefore MACD) is pandas `ewm(span=n, adjust=False)`, which is
  seeded with the first bar's value and has no warm-up NaNs. TradingView's
  `ta.ema` is seeded differently (it starts from a simple average and is `na`
  during warm-up), so early values and early crossovers differ.
* Warm-up behaviour of `not`: under this language's three-valued (Kleene)
  semantics, `not` of a condition that is unknown during an indicator's
  warm-up stays unknown and does not fire. TradingView `na` handling differs,
  so signals in the first bars may not match.
* A `#` inside a Pine expression starts a comment in this language and
  silently truncates the rest of that line (e.g. `long = close > open # x` is
  translated as `close > open`). TradingView uses `#` for colour literals,
  which are not supported here.

Behaviour change compared with the old converter: `crossover(a, b)` now means a
real crossover (true only on the crossing bar). The old converter turned it
into `a > b`.

## Residual risks

1. **Shared-process DoS.** One evaluation is bounded (at most 5M element-ops,
   about 40 MB of float64 intermediates, well under 1 s). Nothing limits *how
   many* evaluations or `yfinance` fetches a user can trigger. Rate limiting
   and per-session quotas are still needed.
2. **Dependence on pandas/numpy.** The evaluator only calls fixed
   rolling/ewm/shift/arithmetic functions. A memory-safety bug in those
   libraries triggered by crafted numeric data is not covered here.
3. **Audit-hook evidence is not a sandbox.** The fuzz tests, the corpus, and
   28 valid programs that run to completion show that no
   `exec`/`compile`/`import`/`open`/`os.system`/`subprocess.Popen` audit
   events fire for the inputs tried. (A deliberately mutated evaluator that
   calls `compile` makes those 28 tests fail.) The real guarantee is
   structural: the language has no route to Python objects. The process still
   runs with the app's full privileges.
4. **The AST checker is a tripwire.** It catches the direct spellings and the
   listed indirect forms, and it enforces occurrence budgets at pinned sites.
   The "Known NOT covered" list near the top of this document shows spellings
   that pass it, and a determined author can invent others. The security
   guarantee rests on the grammar, the typed AST and the fixed op dispatch, not
   on the checker. Code review is still needed for changes near the evaluator.
5. **User text in error messages.** Errors quote at most two snippets of at
   most 20 characters of input each and show them with `st.error`, which renders Markdown without HTML. That
   allows cosmetic Markdown in the error box and nothing more.
6. **Semantic surprises.** `rsi` is the simple-average RSI used by the
   built-ins, not TradingView's Wilder RSI. `ema`/`macd`/`atr` have no warm-up
   gap (matching the built-ins), unlike `sma`/`bbands`/`rsi`. The Pine
   translation of crossover differs from the old heuristic, Pine shorts only
   close positions, and `/` and `not` behave differently from TradingView.
7. **Numeric and data edge cases.** Fields are converted to float64, so
   integer values above 2^53 (e.g. very large volumes) lose exactness.
   Complex-dtype columns are not rejected by `check_data`: they count as
   numeric, and the float64 conversion silently drops the imaginary part.
   `evaluate()` checks that rule values are three-valued conditions with an
   `assert`, which is skipped under `python -O`. The invariant is guaranteed by
   the compiler's type checks, but it is not enforced at run time in optimized
   mode.
8. **Tooling.** `mypy src/strategy_lang` passes only with
   `--ignore-missing-imports`, because pandas stubs are not installed. Without
   that flag it reports missing-stub errors.
9. **Latent mass-assignment sink.** `AuthManager.update_user` in `src/auth.py`
   calls `setattr(user, key, value)` for any keyword argument that matches an
   existing attribute. Nothing calls it today, but a future caller that passes
   request data through would let a user overwrite fields such as a password
   hash or role. It is pinned in the checker allowlist, not fixed.
10. **Ticker validation.** The pattern still allows Windows device names such
   as `CON` or `NUL`, which are special only on Windows hosts. The pattern adds
   an optional leading `^` to the specified regex so that index symbols such as
   `^GSPC` keep working.
11. **Things not reviewed here:** `pickle.loads` of Redis/file cache entries
   (`src/cache_manager.py`) and `pickle.load` in `src/utils.load_cache`; the
   backtester executing on the signal bar's own close (look-ahead) and
   `signals.loc[date]` misbehaving on duplicate index entries; unpinned
   requirements.
