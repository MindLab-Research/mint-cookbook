"""A static check of the viewer's script, and a way to run it without a browser.

``unsafe_interpolations(source)`` reads plain JavaScript and reports every ``${...}`` in a template literal
whose value could carry text from a run into the page unescaped. It fails closed: an interpolation passes
only when it is built from

- a string, number or untagged template literal (every template is checked the same way);
- a call to ``esc`` or ``num``, or to a function of the script whose every ``return`` passes this check;
- a value that is a number or a boolean whatever its operands are (``a - b``, ``a === b``, ``!a``,
  ``x.toFixed(1)``, ``Math.round(x)``);
- a local name whose every assignment in the file passes this check, and that is nowhere a parameter, a
  destructured name or a loop variable;
- ``list.map(callback).join("...")`` where the callback returns such a value;
- a conditional or a ``+`` of the above.

A template tagged ``txt`` is plain text (a key, a URL, a ``textContent``): its interpolations are free,
and its value counts as unescaped, so it cannot reach the page without ``esc``.

``render_states(...)`` runs the script under Node with a stub document, where Node is installed, and
returns what it drew; ``Markup`` reads that back the way a browser's parser would.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

IDENT = r"[A-Za-z_$][\w$]*"
FILL = "\x00"  # stands for the inside of a string, template, regular expression
REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^")
REGEX_WORDS = {"return", "typeof", "case", "of", "in", "do", "else", "void"}
OPEN, CLOSE = "([{", ")]}"
# Escaping and number formatting: trusted by name, and pinned by text in the tests.
BASE_FUNCTIONS = {"esc", "num", "Number"}
NUMERIC_METHODS = ("toFixed", "toPrecision", "toExponential", "charCodeAt")
KEEP_LIST = ("filter", "slice", "reverse", "sort")  # an array of fragments stays one
LITERALS = {"null", "undefined", "true", "false"}
PLAIN_TEXT_TAG = "txt"


def scan(src: str, i: int = 0, *, until_brace: bool = False) -> tuple[list[tuple[str, int, int, tuple]], int]:
    """Lex code from ``i``: ``(kind, start, end, interpolations)`` for every string (``str``), template
    (``tpl``), regular expression (``re``) and comment (``com``). With ``until_brace`` the scan stops at
    the ``}`` that closes a ``${``. Returns the tokens and the index where the scan stopped."""
    tokens: list[tuple[str, int, int, tuple]] = []
    depth, last, n = 0, "", len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            tokens.append(("str", i, j + 1, ()))
            i, last = j + 1, c
        elif c == "`":
            j, exprs = i + 1, []
            while src[j] != "`":
                if src[j] == "\\":
                    j += 2
                elif src.startswith("${", j):
                    _, end = scan(src, j + 2, until_brace=True)
                    exprs.append((j + 2, end))
                    j = end + 1
                else:
                    j += 1
            tokens.append(("tpl", i, j + 1, tuple(exprs)))
            i, last = j + 1, c
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            tokens.append(("com", i, j, ()))
            i = j
        elif src.startswith("/*", i):
            j = src.index("*/", i) + 2
            tokens.append(("com", i, j, ()))
            i = j
        elif c == "/" and (not last or last in REGEX_AFTER or _word_before(src, i) in REGEX_WORDS):
            j, in_class = i + 1, False
            while src[j] != "/" or in_class:
                if src[j] == "\\":
                    j += 1
                elif src[j] == "[":
                    in_class = True
                elif src[j] == "]":
                    in_class = False
                j += 1
            j += 1
            while j < n and src[j].isalpha():
                j += 1
            tokens.append(("re", i, j, ()))
            i, last = j, ")"
        else:
            if until_brace and c == "{":
                depth += 1
            elif until_brace and c == "}":
                if depth == 0:
                    return tokens, i
                depth -= 1
            if not c.isspace():
                last = c
            i += 1
    if until_brace:
        raise ValueError("unterminated ${ in a template literal")
    return tokens, n


def _word_before(src: str, i: int) -> str:
    match = re.search(rf"({IDENT})\s*$", src[max(0, i - 24):i])
    return match.group(1) if match else ""


class Code:
    """Source text with a same-length mask in which literals are opaque, so that operators and brackets
    found in the mask are real ones."""

    def __init__(self, text: str, mask: str | None = None, tokens: list | None = None, offset: int = 0,
                 origin: int = 0):
        self.text = text
        if mask is None:
            tokens, _ = scan(text)
            chars = list(text)
            for kind, start, end, _exprs in tokens:
                keep = 0 if kind == "com" else 1  # a string or template keeps its opening delimiter
                fill = " " if kind == "com" else FILL
                chars[start + keep:end] = fill * (end - start - keep)
                if kind == "re":
                    chars[start] = FILL
            mask = "".join(chars)
        # `offset`: where this slice starts in the text its tokens index; `origin`: where that text
        # starts in the file.
        self.mask, self.tokens, self.offset, self.origin = mask, tokens or [], offset, origin

    def __getitem__(self, span: slice) -> Code:
        start, stop, _ = span.indices(len(self.text))
        return Code(self.text[start:stop], self.mask[start:stop], self.tokens, self.offset + start, self.origin)

    @property
    def position(self) -> int:
        """Index of this code in the file."""
        return self.origin + self.offset

    def __len__(self) -> int:
        return len(self.text)

    def strip(self) -> Code:
        left = len(self.mask) - len(self.mask.lstrip())
        right = len(self.mask.rstrip())
        return self[left:right] if right > left else self[0:0]

    def token(self) -> tuple[str, int, int, tuple] | None:
        """The literal this code is, when it is exactly one string or template."""
        for kind, start, end, exprs in self.tokens:
            if start == self.offset and end == self.offset + len(self.text) and kind in ("str", "tpl"):
                return kind, start, end, exprs
        return None

    def closing(self, i: int) -> int:
        """Index of the bracket that closes the one at ``i``; ``-1`` when it is not closed here."""
        depth = 0
        for j in range(i, len(self.mask)):
            if self.mask[j] in OPEN:
                depth += 1
            elif self.mask[j] in CLOSE:
                depth -= 1
                if depth == 0:
                    return j
        return -1

    def top(self, operators: tuple[str, ...]) -> list[tuple[int, str]]:
        """Positions of ``operators`` outside every bracket, longest match first."""
        found, depth, j, mask = [], 0, 0, self.mask
        ordered = sorted(operators, key=len, reverse=True)
        while j < len(mask):
            c = mask[j]
            if c in OPEN:
                depth += 1
            elif c in CLOSE:
                depth -= 1
            elif depth == 0:
                hit = next((op for op in ordered if mask.startswith(op, j)), None)
                if hit:
                    found.append((j, hit))
                    j += len(hit)
                    continue
            j += 1
        return found

    def split(self, at: list[tuple[int, str]]) -> list[Code]:
        parts, start = [], 0
        for position, operator in at:
            parts.append(self[start:position])
            start = position + len(operator)
        return [*parts, self[start:]]


ALL_OPERATORS = ("=>", "===", "!==", "==", "!=", "<=", ">=", "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=",
                 "/=", "**", "...", "<", ">", "?", ":", "+", "-", "*", "/", "%", "!", "=", ",", ";")


def _binary(code: Code, position: int) -> bool:
    """Whether the ``+`` or ``-`` at ``position`` has an operand on its left."""
    before = code.mask[:position].rstrip()
    return bool(before) and (before[-1].isalnum() or before[-1] in "_$)]}'\"`" + FILL)


@dataclass
class Environment:
    names: set[str] = field(default_factory=set)  # local names that always hold a safe value
    lists: set[str] = field(default_factory=set)  # local names that always hold an array of safe values
    functions: set[str] = field(default_factory=lambda: set(BASE_FUNCTIONS))  # their result is always safe


def unwrap(code: Code) -> Code:
    code = code.strip()
    while len(code) > 1 and code.mask[0] == "(" and code.closing(0) == len(code) - 1:
        code = code[1:-1].strip()
    return code


def _method_call(code: Code) -> tuple[Code, str, Code] | None:
    """``receiver.name(arguments)`` when the whole code is one such call."""
    if not code.mask.endswith(")"):
        return None
    depth = 0
    for j in range(len(code) - 1, -1, -1):
        if code.mask[j] in CLOSE:
            depth += 1
        elif code.mask[j] in OPEN:
            depth -= 1
            if depth == 0:
                match = re.search(rf"\.({IDENT})$", code.mask[:j])
                return (code[:match.start()], match.group(1), code[j + 1:-1]) if match else None
    return None


def _returns(body: Code) -> list[Code] | None:
    """The expression of every ``return`` in a block; ``None`` when it has no ``return`` with a value."""
    found = []
    for match in re.finditer(r"(?<![\w$.])return\b", body.mask):
        expression = body[match.end():_statement_end(body, match.end(), ";")]
        if expression.strip().text:
            found.append(expression)
    return found or None


def arrow_safe(code: Code, env: Environment) -> bool:
    """An arrow function whose result is always safe."""
    code = unwrap(code)
    arrows = [position for position, operator in code.top(("=>",)) if operator == "=>"]
    if not arrows:
        return False
    body = code[arrows[0] + 2:].strip()
    if body.mask.startswith("{") and body.closing(0) == len(body) - 1:
        returns = _returns(body[1:-1])
        return bool(returns) and all(is_safe(expression, env) for expression in returns)
    return is_safe(body, env)


def is_safe_list(code: Code, env: Environment) -> bool:
    """An array whose every element is safe."""
    code = unwrap(code)
    if re.fullmatch(IDENT, code.mask):
        return code.text in env.lists
    question = _ternary(code)
    if question:
        return is_safe_list(question[1], env) and is_safe_list(question[2], env)
    if code.mask.startswith("[") and code.closing(0) == len(code) - 1:
        items = [item.strip() for item in code[1:-1].split(code[1:-1].top((",",)))]
        return all(is_safe_list(item[3:], env) if item.mask.startswith("...") else is_safe(item, env)
                   for item in items if item.text)
    call = _method_call(code)
    if call:
        receiver, name, arguments = call
        if name == "map":
            return arrow_safe(arguments, env)
        if name in KEEP_LIST:
            return is_safe_list(receiver, env)
        if name == "concat":
            return is_safe_list(receiver, env) and is_safe_list(arguments, env)
        if name == "from" and receiver.text.strip() == "Array":
            parts = arguments.split(arguments.top((",",)))
            return len(parts) == 2 and arrow_safe(parts[1], env)
    return False


def _ternary(code: Code) -> tuple[Code, Code, Code] | None:
    marks = code.top(("?.", "??", "?", ":"))
    start = next((k for k, (_, operator) in enumerate(marks) if operator == "?"), None)
    if start is None:
        return None
    open_questions = 0
    for position, operator in marks[start:]:
        if operator == "?":
            open_questions += 1
        elif operator == ":":
            open_questions -= 1
            if open_questions == 0:
                question = marks[start][0]
                return code[:question], code[question + 1:position], code[position + 1:]
    return None


def is_safe(code: Code, env: Environment) -> bool:
    """Whether the value of this expression can be put into HTML as it is."""
    code = unwrap(code)
    if not code.text:
        return False
    marks = code.top(ALL_OPERATORS)
    operators = {operator for _, operator in marks}
    if "=>" in operators or "=" in operators or "," in operators or ";" in operators:
        return False  # a function, an assignment or a sequence is not a value this check follows
    question = _ternary(code)
    if question:
        return is_safe(question[1], env) and is_safe(question[2], env)
    for group in (("??",), ("||",), ("&&",)):
        at = [mark for mark in marks if mark[1] in group]
        if at:
            return all(is_safe(part, env) for part in code.split(at))
    if operators & {"===", "!==", "==", "!=", "<=", ">=", "<", ">"}:
        return True  # a comparison is a boolean
    plus = [mark for mark in marks if mark[1] == "+" and _binary(code, mark[0])]
    if plus:
        return all(is_safe(part, env) for part in code.split(plus))
    if any(operator in ("*", "/", "%", "**") or (operator == "-" and _binary(code, position))
           for position, operator in marks):
        return True  # arithmetic other than + always gives a number
    if code.mask[0] in "!-+":
        return True  # a boolean or a number
    token = code.token()
    if token:
        return True  # a string, or an untagged template (its own interpolations are checked separately)
    if re.fullmatch(r"\d[\d_.eE]*", code.mask) or code.text in LITERALS:
        return True
    if re.fullmatch(IDENT, code.mask):
        return code.text in env.names
    plain_call = re.match(rf"({IDENT})\(", code.mask)
    if plain_call and code.closing(plain_call.end() - 1) == len(code) - 1:
        return plain_call.group(1) in env.functions
    if re.match(rf"Math\.{IDENT}\(", code.mask) and code.closing(code.mask.index("(")) == len(code) - 1:
        return True  # every Math function returns a number
    call = _method_call(code)
    if call:
        receiver, name, arguments = call
        if name in NUMERIC_METHODS:
            return True  # a number as text, or a TypeError
        if name == "join":
            return arguments.strip().token() is not None and arguments.strip().token()[0] == "str" \
                and is_safe_list(receiver, env)
    return False


def regions(source: str) -> list[Code]:
    """The source, and the code of every ``${...}`` in it, at every depth."""
    found, queue = [], [Code(source)]
    while queue:
        code = queue.pop()
        found.append(code)
        for kind, _start, _end, exprs in code.tokens:
            if kind == "tpl":
                queue.extend(Code(code.text[start:end], origin=code.origin + start) for start, end in exprs)
    return found


def _identifiers(mask: str) -> set[str]:
    """The names a parameter list or a destructuring pattern binds: in ``{ key: name }`` that is ``name``."""
    pattern = re.sub(rf"{IDENT}\s*:", "", mask)
    return set(re.findall(rf"(?<![\w$.]){IDENT}", pattern)) - {"const", "let", "var", "of", "in"}


def _statement_end(code: Code, start: int, stops: str) -> int:
    """Where the expression starting at ``start`` ends: a ``stops`` character outside brackets, or the
    bracket that closes its surroundings."""
    depth = 0
    for j in range(start, len(code)):
        c = code.mask[j]
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            if depth == 0:
                return j
            depth -= 1
        elif depth == 0 and c in stops:
            return j
    return len(code)


@dataclass
class Facts:
    tainted: set[str] = field(default_factory=set)  # parameters, destructured names, loop variables
    assignments: dict[str, list[Code]] = field(default_factory=dict)
    pushes: dict[str, list[Code]] = field(default_factory=dict)
    declared_functions: dict[str, list[Code]] = field(default_factory=dict)  # name -> bodies
    mutated: set[str] = field(default_factory=set)  # written through an index or an in-place method
    defined: dict[str, int] = field(default_factory=dict)  # how many declarations each name has
    sinks: list[Code] = field(default_factory=list)  # right-hand sides of `.innerHTML = `


def facts(source: str) -> Facts:
    out = Facts()
    for code in regions(source):
        mask = code.mask
        for match in re.finditer(rf"(?<![\w$.])function\s+({IDENT})\s*\(", mask):
            close = code.closing(match.end() - 1)
            out.tainted |= _identifiers(mask[match.end():close])
            brace = mask.index("{", close)
            out.declared_functions.setdefault(match.group(1), []).append(code[brace + 1:code.closing(brace)])
        for match in re.finditer(r"=>", mask):
            before = mask[:match.start()].rstrip()
            if before.endswith(")"):
                depth = 0
                for j in range(len(before) - 1, -1, -1):
                    depth += (before[j] in CLOSE) - (before[j] in OPEN)
                    if depth == 0:
                        out.tainted |= _identifiers(before[j:])
                        break
            else:
                out.tainted |= set(re.findall(rf"({IDENT})$", before))
        for match in re.finditer(r"(?<![\w$.])catch\s*\(([^)]*)\)", mask):
            out.tainted |= _identifiers(match.group(1))
        for match in re.finditer(rf"(?<![\w$.])(?!(?:if|for|while|switch|catch|function|return)\b){IDENT}\s*"
                                 r"\(([^()]*)\)\s*\{", mask):
            out.tainted |= _identifiers(match.group(1))  # the parameters of a method written `name(a) { }`
        for match in re.finditer(r"(?<![\w$)\]])[\[{]([^\[\]{}=;]*)[\]}]\s*=(?![=>])", mask):
            out.tainted |= _identifiers(match.group(1))  # a destructuring assignment
        for match in re.finditer(r"(?<![\w$.])(?:const|let|var)\b", mask):
            end = _statement_end(code, match.end(), ";")
            declaration = code[match.end():end]
            for declarator in declaration.split(declaration.top((",",))):
                text = declarator.mask.strip()
                if not re.match(rf"{IDENT}\s*(=(?!=)|$)", text):  # a pattern, or `x of xs`
                    out.tainted |= _identifiers(re.split(r"=(?!=)|\sof\s|\sin\s", text, maxsplit=1)[0])
        for match in re.finditer(rf"(?<![\w$.])({IDENT})\s*(?:\+|\?\?|\|\||&&)?=(?![=>])", mask):
            end = _statement_end(code, match.end(), ",;")
            out.assignments.setdefault(match.group(1), []).append(code[match.end():end])
        for match in re.finditer(rf"(?<![\w$.])({IDENT})\s*(?:\[[^\]]*\]\s*[-+*/%]?=(?!=)|\.(?:unshift|splice|fill)\()",
                                 mask):
            out.mutated.add(match.group(1))
        for match in re.finditer(rf"(?<![\w$.])(?:const|let|var|function)\s+({IDENT})", mask):
            out.defined[match.group(1)] = out.defined.get(match.group(1), 0) + 1
        for match in re.finditer(rf"(?<![\w$.])({IDENT})\.push\(", mask):
            out.pushes.setdefault(match.group(1), []).append(code[match.end():code.closing(match.end() - 1)])
        for match in re.finditer(r"\.innerHTML\s*=(?!=)", mask):
            out.sinks.append(code[match.end():_statement_end(code, match.end(), ";")])
    return out


def environment(source: str) -> Environment:
    """The names, lists and functions of ``source`` that are safe, as a least fixed point."""
    known, env = facts(source), Environment()
    while True:
        size = (len(env.names), len(env.lists), len(env.functions))
        for name, values in known.assignments.items():
            if name in known.tainted:
                continue
            pushed = known.pushes.get(name, [])
            if all(is_safe(value, env) for value in values) and not pushed:
                env.names.add(name)
            if name not in known.mutated and all(is_safe_list(value, env) for value in values) and all(
                    is_safe(value, env) for value in pushed):
                env.lists.add(name)
            if all(arrow_safe(value, env) for value in values):
                env.functions.add(name)
        for name, bodies in known.declared_functions.items():
            returned = [_returns(body) for body in bodies]
            if name not in known.tainted and name not in known.assignments and all(returned) and all(
                    is_safe(expression, env) for expressions in returned for expression in expressions):
                env.functions.add(name)
        if size == (len(env.names), len(env.lists), len(env.functions)):
            return env


def unsafe_interpolations(source: str) -> list[str]:
    """Every interpolation that may put unescaped text into the page, as ``line N: ${...}``; and every
    ``innerHTML`` assignment whose value is not safe."""
    env, known, problems = environment(source), facts(source), []

    def line(position: int) -> int:
        return source.count("\n", 0, position) + 1

    for name in sorted(BASE_FUNCTIONS - {"Number"}):  # trusted by name: there must be one of each, never shadowed
        if known.defined.get(name, 0) > 1 or name in known.tainted or len(known.assignments.get(name, [])) > 1:
            problems.append((0, f"`{name}` is defined more than once"))

    for code in regions(source):
        for kind, start, _end, exprs in code.tokens:
            if kind != "tpl":
                continue
            tag = re.search(rf"({IDENT})$", code.text[:start])
            if tag:
                if tag.group(1) != PLAIN_TEXT_TAG:
                    problems.append((line(code.origin + start), f"template tagged `{tag.group(1)}`"))
                continue
            for begin, end in exprs:
                expression = Code(code.text[begin:end])
                if not is_safe(expression, env):
                    problems.append((line(code.origin + begin), f"${{{expression.text.strip()}}}"))
    for sink in known.sinks:
        if not is_safe(sink, env):
            problems.append((line(sink.position), f"innerHTML = {sink.text.strip()}"))
    return [f"line {number}: {what}" for number, what in sorted(set(problems))]


# ===== Running the script without a browser =====

NODE = shutil.which("node")
HARNESS = r"""
// Runs the viewer's script against a stub document and a bundle, and records what it draws for each URL state.
const fs = require("fs");
const vm = require("vm");
const [appPath, bundlePath, statesPath, outPath] = process.argv.slice(2);
const bundleText = fs.readFileSync(bundlePath, "utf8");
const { states, clicks, typed, storage, denied } = JSON.parse(fs.readFileSync(statesPath, "utf8"));
const refuse = () => { if (denied) throw new Error("storage is not available"); };
const nodes = {};
function node(id) {
  if (!nodes[id]) {
    nodes[id] = { id, innerHTML: "", textContent: id === "bundle" ? bundleText : "", hidden: false, dataset: {},
      value: "", style: {}, open: false, setAttribute() {}, querySelectorAll() { return []; },
      querySelector() { return null; }, contains() { return false; }, focus() {}, setSelectionRange() {},
      getBoundingClientRect() { return { left: 0, top: 0, width: 320, height: 150 }; } };
  }
  return nodes[id];
}
const listeners = { document: {}, window: {} };
let panels = [];  // the panels of the page as it is now: a pointer over one moves the crosshair of all
const document = { readyState: "complete", hidden: false, documentElement: { dataset: {} }, body: { append() {} },
  getElementById: node, querySelectorAll(selector) { return selector === "svg[data-panel]" ? panels : []; },
  querySelector() { return null; },
  addEventListener(type, fn) { (listeners.document[type] ||= []).push(fn); },
  createElement() { return { style: {}, click() {}, remove() {}, select() {} }; } };
const location = { search: "", hash: "" };
const window = { innerWidth: 1400, innerHeight: 900,
  addEventListener(type, fn) { (listeners.window[type] ||= []).push(fn); } };
const sandbox = { document, window, location,
  history: { replaceState(state, title, url) { location.hash = String(url); } },  // the page keeps its address
  localStorage: { getItem(key) { refuse(); return key in storage ? storage[key] : null; },
    setItem(key, value) { refuse(); storage[key] = String(value); } },
  setInterval() {}, setTimeout() {}, clearTimeout() {},
  URLSearchParams, console, navigator: {}, URL, Blob: function () {} };
vm.createContext(sandbox);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String((e && e.stack) || e)));
const settle = async () => { for (let i = 0; i < 60; i += 1) await new Promise((r) => setImmediate(r)); };
const decode = (text) => text.replace(/&#(\d+);/g, (_, c) => String.fromCharCode(c));
const move = (target, x) => {
  const event = { target: { closest: () => target }, clientX: x, clientY: 5 };
  for (const fn of listeners.document.mousemove || []) fn(event);
  return node("tip").hidden ? "" : node("tip").innerHTML;
};
// An element of the drawn page, as far as the script looks at one: its tag and its data attributes.
const element = (tag, attributes) => {
  const dataset = {}, hover = { innerHTML: "" };
  for (const [, name, value] of attributes.matchAll(/ data-([a-z]+)="([^"]*)"/g)) dataset[name] = decode(value);
  return { tagName: tag.toUpperCase(), dataset, hover, disabled: / disabled\b/.test(attributes),
    querySelector: () => hover, getBoundingClientRect: () => ({ left: 0, top: 0, width: 460, height: 232 }) };
};
const elements = (page, attribute) => [...page.matchAll(/<([a-z]+)\b([^>]*)>/g)]
  .filter(([, , attributes]) => attributes.includes(attribute)).map(([, tag, attributes]) => element(tag, attributes));
const go = async (state) => {
  location.hash = state;
  for (const fn of listeners.window.hashchange || []) fn();
  await settle();
};
const drawn = () => {  // the page as it is now, and every tooltip a pointer can raise on it
  const page = node("page").innerHTML, tips = [];
  for (const [, t] of page.matchAll(/ data-t="(\d+)"/g)) tips.push(move({ dataset: { t } }, 5));
  for (const [, tip] of page.matchAll(/ data-tip="([^"]*)"/g)) {
    tips.push(move({ dataset: { tip: decode(tip) } }, 5));
  }
  for (const [, chart] of page.matchAll(/ data-chart="([^"]*)"/g)) {
    const hover = { innerHTML: "" };
    tips.push(move({ dataset: { chart: decode(chart) }, querySelector: () => hover,
      getBoundingClientRect: () => ({ left: 0, width: 320 }) }, 200), hover.innerHTML);
  }
  panels = elements(page, ' data-panel="');
  for (const panel of panels) {
    for (const x of [50, 140, 230, 320, 410]) {
      tips.push(move(panel, x), ...panels.map((other) => other.hover.innerHTML));
    }
  }
  for (const fn of listeners.document.mouseleave || []) fn({});  // the pointer leaves the page
  return { page, tips, left: panels.map((panel) => panel.hover.innerHTML), run: node("run").innerHTML,
    compare: node("compare-list").innerHTML, tabs: node("tabs").innerHTML, alert: node("alert").textContent,
    foot: node("foot").textContent };
};
const click = async (target) => {
  const event = { target: { closest: () => target }, clientX: 230, clientY: 5, preventDefault() {} };
  for (const fn of listeners.document.click || []) fn(event);
  await settle();
};
(async () => {
  const out = {};
  try {
    location.hash = states[0] || "";
    vm.runInContext(fs.readFileSync(appPath, "utf8"), sandbox, { filename: "app.js" });
    await settle();
    for (const state of states) {
      await go(state);
      out[state] = drawn();
    }
    for (const [state, text] of [...typed, ...typed.slice(0, 1).map(([state]) => [state, ""])]) {
      await go(state);  // what is typed into the metric search; at the end the search is cleared again
      for (const fn of listeners.document.input || []) {
        fn({ target: { id: "metric-filter", value: text, dataset: {}, selectionStart: text.length } });
      }
      await settle();
      if (text) out[`${state} type ${text}`] = drawn();
    }
    // Then the clicks: every element of `state` with `data-act="<act>"`, each from a fresh page.
    for (const [state, act] of clicks) {
      await go(state);
      const count = elements(node("page").innerHTML, ` data-act="${act}"`).length;
      for (let k = 0; k < Math.min(count, 16); k += 1) {
        await go(state);
        const target = elements(node("page").innerHTML, ` data-act="${act}"`)[k];
        if (!target) break;
        await click(target);
        out[`${state} click ${act} ${k}`] = { ...drawn(), hash: location.hash };
      }
    }
  } catch (e) { errors.push(String((e && e.stack) || e)); }
  fs.writeFileSync(outPath, JSON.stringify({ out, errors, storage }));
})();
"""


def render_states(script: str, bundle: dict[str, Any], states: list[str], scratch: Path, *,
                  clicks: list[tuple[str, str]] | tuple = (), typed: list[tuple[str, str]] | tuple = (),
                  storage: dict[str, str] | None = None, storage_denied: bool = False) -> dict[str, Any] | None:
    """What ``script`` draws from ``bundle`` at each URL state (``#tab=...&run=...``), under Node with a stub
    document: ``{"out": {state: {"page", "tips", "run", "compare", "tabs", "alert", "foot"}}, "errors": [...],
    "storage": {...}}``.

    ``tips`` are the tooltips of every token, every ``data-tip`` and every chart on the page, and of every
    panel under a pointer at five places across it (with the crosshairs all the panels draw for it);
    ``left`` is what each panel's crosshair layer holds once the pointer has left the page.
    ``alert`` is the page's own error banner. Each ``(state, act)`` of ``clicks`` clicks, one fresh page at
    a time, every element of ``state`` that carries ``data-act="<act>"`` (the first sixteen), and what the
    page shows afterwards is kept under ``"<state> click <act> <k>"`` with the ``hash`` it wrote. Each
    ``(state, text)`` of ``typed`` types ``text`` into the metric search, kept under ``"<state> type <text>"``.
    ``storage`` is what ``localStorage`` holds before, and the answer's ``storage`` is what it holds after;
    with ``storage_denied`` every use of it throws, as in a sandboxed page.
    ``None`` when Node is not installed: the static check above still applies."""
    if NODE is None:
        return None
    scratch.mkdir(parents=True, exist_ok=True)
    names = {"app": "app.js", "bundle": "bundle.json", "states": "states.json", "harness": "harness.js"}
    asked = {"states": states, "clicks": list(clicks), "typed": list(typed), "storage": storage or {},
             "denied": storage_denied}
    for name, text in (("app", script), ("bundle", json.dumps(bundle)), ("states", json.dumps(asked)),
                       ("harness", HARNESS)):
        (scratch / names[name]).write_text(text, encoding="utf-8")
    out = scratch / "out.json"
    done = subprocess.run([NODE, names["harness"], names["app"], names["bundle"], names["states"], out.name],
                          cwd=scratch, capture_output=True, text=True, timeout=120, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"the script could not be run: {done.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


class Markup(HTMLParser):
    """An HTML fragment as a parser sees it: the tags it opens, their attributes, and its text."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.tags: set[str] = set()
        self.attributes: list[tuple[str, str, str]] = []  # (tag, name, value)
        self.text: list[str] = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)
        self.attributes.extend((tag, name, value or "") for name, value in attrs)

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    @property
    def shown(self) -> str:
        """Everything a reader or a script could get at as text: text nodes and attribute values."""
        return "\n".join([*self.text, *(value for _, _, value in self.attributes)])

    def injected(self) -> list[str]:
        """Signs that data became markup: an element or an attribute the page never writes."""
        found = sorted(self.tags & {"img", "script", "iframe", "object", "embed", "link", "meta", "base", "form"})
        found += sorted({f"{tag}[{name}]" for tag, name, value in self.attributes
                         if name.startswith("on") or name in ("src", "srcdoc", "href", "action", "formaction")
                         and not value.startswith("#")})
        return found


TABS = ("overview", "trajectories", "audit", "timeline")
ACTS = ("drill", "step", "metric", "lock", "ema", "goto", "latest", "pin")


def overview_clicks(run: str) -> list[tuple[str, str]]:
    """Every kind of button the Overview of ``run`` has, pressed: a finding's jump, a step chip, a metric
    link, a panel (which locks a step), the smoothing switch, a locked step's jumps and its release, a pin."""
    locked, drawer = f"#tab=overview&run={run}&step=1", f"#tab=overview&run={run}&explorer=1"
    return [(drawer if act == "pin" else locked, act) for act in ACTS]


def hostile_states(index: list[dict[str, Any]], run: str) -> list[str]:
    """Every tab of ``run``, the Overview with its explorer open, a step locked, the smoothed lines and a
    second run laid over it, each rollout of ``index`` as a trajectory, and each one's token audit in every
    colouring: all the places a row is drawn."""
    states = [f"#tab={tab}&run={run}" for tab in TABS]
    states += [f"#tab=overview&run={run}&explorer=1", f"#tab=overview&run={run}&step=1&ema=1",
               f"#tab=metrics&run={run}&cmp={run}", f"#tab=trajectories&run={run}&group=1",
               f"#tab=audit&run={run}&step=1", f"#tab=timeline&run={run}&step=1"]
    for row in index:
        states.append(f"#tab=trajectories&run={run}&i={row['i']}")
        states += [f"#tab=audit&run={run}&i={row['i']}&seg=0&mode={mode}"
                   for mode in ("weight", "drift", "ratio", "version")]
    return states


def drawing_problems(drawn: dict[str, Any]) -> list[str]:
    """What went wrong while the page was drawn: an exception, the page's own error banner, or run data
    that became an element or an attribute."""
    problems = [f"exception: {error.splitlines()[0]}" for error in drawn["errors"]]
    for state, parts in drawn["out"].items():
        if parts["alert"]:
            problems.append(f"{state}: {parts['alert']}")
        if not parts["page"]:
            problems.append(f"{state}: nothing was drawn")
        for html in (parts["page"], parts["run"], parts["compare"], parts["tabs"], *parts["tips"]):
            problems += [f"{state}: {found}" for found in Markup(html).injected()]
    return sorted(set(problems))


def shown(drawn: dict[str, Any], state: str | None = None) -> str:
    """The text and attribute values of everything drawn, in one state or in all of them."""
    states = drawn["out"].values() if state is None else [drawn["out"][state]]
    return "\n".join(Markup(html).shown for parts in states
                     for html in (parts["page"], parts["run"], parts["compare"], parts["tabs"], *parts["tips"]))
