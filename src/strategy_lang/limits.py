"""Hard resource limits for the strategy language.

All limits are inclusive: a value equal to the limit is accepted, one more is
rejected with :class:`~src.strategy_lang.errors.LimitExceeded`.
"""

# --- source / lexer -------------------------------------------------------
MAX_SOURCE_CHARS = 4000       # characters in the program text
MAX_TOKENS = 1200             # tokens produced by the lexer (EOF not counted)
MAX_IDENT_LEN = 32            # characters in an identifier
MAX_NUMBER_CHARS = 32         # characters in a numeric literal
MAX_NUMERIC_LITERAL = 1e9     # absolute value of a numeric literal

# --- parser ---------------------------------------------------------------
MAX_AST_NODES = 300           # expression nodes in the whole program
MAX_DEPTH = 20                # nesting: parentheses, call argument lists, unary '-' and 'not'
MAX_LETS = 32                 # 'let' statements
MAX_INDICATOR_CALLS = 24      # function calls (sma, ema, ..., crossover) in the source

# --- compiler -------------------------------------------------------------
MIN_WINDOW = 1                # smallest window / period argument
MAX_WINDOW = 1000             # largest window / period argument

# --- evaluator ------------------------------------------------------------
MAX_BARS = 50_000             # rows of price data
MAX_COST = 5_000_000          # compiled DAG nodes x bars, checked before evaluation
