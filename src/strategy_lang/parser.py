"""Recursive-descent parser for the strategy language.

Grammar (newlines are ordinary whitespace; ``#`` starts a comment)::

    program    := statement+                      (at least one rule)
    statement  := 'let' IDENT '=' expr
                | ('entry' | 'exit') 'when' expr
    expr       := or_expr
    or_expr    := and_expr ('or' and_expr)*
    and_expr   := not_expr ('and' not_expr)*
    not_expr   := 'not' not_expr | comparison
    comparison := additive (('<'|'<='|'>'|'>='|'=='|'!=') additive)?
    additive   := term (('+'|'-') term)*
    term       := unary (('*'|'/') unary)*
    unary      := '-' unary | primary
    primary    := NUMBER | FIELD | IDENT | CALL | '(' expr ')'
    CALL       := FUNCTION '(' [expr (',' expr)*] ')'

Recursion is bounded by ``MAX_DEPTH``: every parenthesised group, call
argument list, unary ``-`` and ``not`` increases a depth counter that raises
:class:`LimitExceeded` long before Python's own recursion limit. Binary
operators are parsed with loops, so long chains such as ``1 + 1 + ...`` do not
recurse (they are bounded by ``MAX_AST_NODES`` instead).
"""

from __future__ import annotations

from . import ast as A
from .compiler import SIGNATURES
from .errors import LimitExceeded, ParseError, snippet
from .lexer import (
    COMMA,
    EOF,
    IDENT,
    KEYWORD,
    LPAREN,
    NUMBER,
    OP,
    RPAREN,
    Token,
    is_int_literal,
    tokenize,
)
from .limits import MAX_AST_NODES, MAX_DEPTH, MAX_INDICATOR_CALLS, MAX_LETS

RESERVED_NAMES = frozenset(A.FIELDS) | frozenset(SIGNATURES)


def _describe(tok: Token) -> str:
    if tok.kind == EOF:
        return "end of input"
    return snippet(tok.text)


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.node_count = 0
        self.call_count = 0
        self.let_count = 0
        self.lets: dict[str, A.Let] = {}

    # -- helpers -----------------------------------------------------------
    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.kind != EOF:
            self.pos += 1
        return tok

    def at(self, kind: str, text: str | None = None) -> bool:
        tok = self.peek()
        return tok.kind == kind and (text is None or tok.text == text)

    def expect(self, kind: str, text: str | None, what: str) -> Token:
        tok = self.peek()
        if tok.kind != kind or (text is not None and tok.text != text):
            raise ParseError(f"expected {what}, found {_describe(tok)}", tok.line, tok.col)
        return self.advance()

    def count_node(self, tok: Token) -> None:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise LimitExceeded(
                f"program has more than {MAX_AST_NODES} expression nodes", tok.line, tok.col
            )

    def descend(self, tok: Token) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise LimitExceeded(
                f"expression is nested more than {MAX_DEPTH} levels deep", tok.line, tok.col
            )

    def ascend(self) -> None:
        self.depth -= 1

    # -- statements --------------------------------------------------------
    def parse_program(self) -> A.Program:
        statements: list[A.Statement] = []
        has_rule = False
        while not self.at(EOF):
            stmt = self.parse_statement()
            statements.append(stmt)
            has_rule = has_rule or isinstance(stmt, A.Rule)
        if not has_rule:
            tok = self.peek()
            raise ParseError(
                "the program needs at least one 'entry when ...' or 'exit when ...' rule",
                tok.line,
                tok.col,
            )
        return A.Program(tuple(statements), self.node_count, self.call_count)

    def parse_statement(self) -> A.Statement:
        tok = self.peek()
        if tok.kind == KEYWORD and tok.text == "let":
            return self.parse_let()
        if tok.kind == KEYWORD and tok.text in ("entry", "exit"):
            self.advance()
            self.expect(KEYWORD, "when", f"'when' after '{tok.text}'")
            condition = self.parse_expr()
            return A.Rule(tok.text, condition, tok.line, tok.col)
        hint = ""
        nxt = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else tok
        if tok.kind == IDENT and nxt.kind == OP and nxt.text == "=":
            hint = f" (did you mean 'let {tok.text[:20]} = ...'?)"
        raise ParseError(
            f"expected 'let', 'entry' or 'exit' at the start of a statement, found "
            f"{_describe(tok)}{hint}",
            tok.line,
            tok.col,
        )

    def parse_let(self) -> A.Let:
        let_tok = self.advance()
        if self.let_count >= MAX_LETS:
            raise LimitExceeded(
                f"program has more than {MAX_LETS} 'let' statements", let_tok.line, let_tok.col
            )
        self.let_count += 1
        name_tok = self.peek()
        if name_tok.kind != IDENT:
            raise ParseError(
                f"expected a name after 'let', found {_describe(name_tok)}",
                name_tok.line,
                name_tok.col,
            )
        self.advance()
        name = name_tok.text
        if name in RESERVED_NAMES:
            raise ParseError(
                f"{snippet(name)} is a built-in name and cannot be redefined", name_tok.line, name_tok.col
            )
        if name in self.lets:
            prev = self.lets[name]
            raise ParseError(
                f"{snippet(name)} is already defined at line {prev.line}", name_tok.line, name_tok.col
            )
        self.expect(OP, "=", f"'=' after 'let {name[:20]}'")
        value = self.parse_expr()
        let = A.Let(name, value, let_tok.line, let_tok.col)
        self.lets[name] = let
        return let

    # -- expressions -------------------------------------------------------
    def parse_expr(self) -> A.Expr:
        return self.parse_or()

    def parse_or(self) -> A.Expr:
        left = self.parse_and()
        while self.at(KEYWORD, "or"):
            tok = self.advance()
            right = self.parse_and()
            self.count_node(tok)
            left = A.BoolOp("or", left, right, tok.line, tok.col)
        return left

    def parse_and(self) -> A.Expr:
        left = self.parse_not()
        while self.at(KEYWORD, "and"):
            tok = self.advance()
            right = self.parse_not()
            self.count_node(tok)
            left = A.BoolOp("and", left, right, tok.line, tok.col)
        return left

    def parse_not(self) -> A.Expr:
        if self.at(KEYWORD, "not"):
            tok = self.advance()
            self.descend(tok)
            operand = self.parse_not()
            self.ascend()
            self.count_node(tok)
            return A.Not(operand, tok.line, tok.col)
        return self.parse_comparison()

    def parse_comparison(self) -> A.Expr:
        left = self.parse_additive()
        tok = self.peek()
        if tok.kind == OP and tok.text in A.COMPARE_OPS:
            self.advance()
            right = self.parse_additive()
            self.count_node(tok)
            node = A.Compare(tok.text, left, right, tok.line, tok.col)
            nxt = self.peek()
            if nxt.kind == OP and nxt.text in A.COMPARE_OPS:
                raise ParseError(
                    "chained comparisons are not supported; combine them with 'and'",
                    nxt.line,
                    nxt.col,
                )
            return node
        return left

    def parse_additive(self) -> A.Expr:
        left = self.parse_term()
        while self.peek().kind == OP and self.peek().text in ("+", "-"):
            tok = self.advance()
            right = self.parse_term()
            self.count_node(tok)
            left = A.BinOp(tok.text, left, right, tok.line, tok.col)
        return left

    def parse_term(self) -> A.Expr:
        left = self.parse_unary()
        while self.peek().kind == OP and self.peek().text in ("*", "/"):
            tok = self.advance()
            right = self.parse_unary()
            self.count_node(tok)
            left = A.BinOp(tok.text, left, right, tok.line, tok.col)
        return left

    def parse_unary(self) -> A.Expr:
        if self.at(OP, "-"):
            tok = self.advance()
            self.descend(tok)
            operand = self.parse_unary()
            self.ascend()
            self.count_node(tok)
            return A.Neg(operand, tok.line, tok.col)
        return self.parse_primary()

    def parse_primary(self) -> A.Expr:
        tok = self.peek()
        if tok.kind == NUMBER:
            self.advance()
            self.count_node(tok)
            assert tok.value is not None
            return A.Number(tok.value, is_int_literal(tok.text), tok.line, tok.col)

        if tok.kind == LPAREN:
            self.advance()
            self.descend(tok)
            inner = self.parse_expr()
            self.ascend()
            self.expect(RPAREN, None, "')'")
            return inner

        if tok.kind == IDENT:
            self.advance()
            name = tok.text
            if self.at(LPAREN):
                return self.parse_call(tok)
            if name in A.FIELDS:
                self.count_node(tok)
                return A.Field(name, tok.line, tok.col)
            if name in self.lets:
                self.count_node(tok)
                return A.Name(name, tok.line, tok.col)
            if name in SIGNATURES:
                raise ParseError(f"function {snippet(name)} must be called with arguments", tok.line, tok.col)
            raise ParseError(
                f"unknown name {snippet(name)}; use a price field ({', '.join(A.FIELDS)}) or a name "
                "defined earlier with 'let'",
                tok.line,
                tok.col,
            )

        if tok.kind == KEYWORD:
            raise ParseError(f"unexpected keyword '{tok.text}' in expression", tok.line, tok.col)
        raise ParseError(f"expected an expression, found {_describe(tok)}", tok.line, tok.col)

    def parse_call(self, name_tok: Token) -> A.Call:
        name = name_tok.text
        if name not in SIGNATURES:
            if name in A.FIELDS or name in self.lets:
                raise ParseError(f"{snippet(name)} is not a function", name_tok.line, name_tok.col)
            raise ParseError(
                f"unknown function {snippet(name)}; allowed functions: {', '.join(sorted(SIGNATURES))}",
                name_tok.line,
                name_tok.col,
            )
        self.call_count += 1
        if self.call_count > MAX_INDICATOR_CALLS:
            raise LimitExceeded(
                f"program has more than {MAX_INDICATOR_CALLS} function calls",
                name_tok.line,
                name_tok.col,
            )
        lparen = self.advance()
        self.descend(lparen)
        args: list[A.Expr] = []
        if not self.at(RPAREN):
            args.append(self.parse_expr())
            while self.at(COMMA):
                self.advance()
                args.append(self.parse_expr())
        self.ascend()
        self.expect(RPAREN, None, f"',' or ')' in call to {name}()")
        self.count_node(name_tok)
        return A.Call(name, tuple(args), name_tok.line, name_tok.col)


def parse(source: str) -> A.Program:
    """Tokenize and parse ``source`` into a :class:`~src.strategy_lang.ast.Program`."""
    return _Parser(tokenize(source)).parse_program()
