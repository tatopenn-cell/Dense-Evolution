import ast
import operator
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QASMCircuit:
    """
    Parsed representation of an OpenQASM 2.0 / 3.0 circuit.

    Attributes
    ----------
    n_qubits : total qubit count declared in qreg / qubit statements
    n_cbits  : total classical bit count declared in creg / bit statements
    ops      : list of op dicts. Every op has a 'type' key:

                 'gate'    unitary gate: 'name' (lowercase, aliases resolved),
                           'qubits' (list[int], absolute indices), 'params'
                           (list[float], evaluated rotation angles)
                 'measure' Z-basis measurement: 'qubit', 'cbit' (the classical
                           bit that stores the result, or None if discarded)
                 'reset'   reset a qubit to |0>: 'qubit'
                 'gphase'  global phase exp(i * params[0]): 'params'
                 'cassign' classical bit assignment: 'target' (cbit), 'op' in
                           {'not', 'copy', 'set'}, 'source' (cbit, for 'not'
                           and 'copy'), 'value' (0 or 1, for 'set')

                 Any op may also carry 'cond': a list of (cbit, value) pairs;
                 the op runs only if every listed classical bit currently
                 holds that value. The key is absent on unconditional ops.

                 Only ``QASMParser(extended=True)`` produces ops other than
                 unconditional 'gate' ops. `to_tuples()` and iteration refuse
                 a circuit that has any (see `is_unitary`).
    """
    n_qubits: int = 0
    n_cbits:  int = 0
    ops: List[Dict] = field(default_factory=list)

    def to_tuples(self) -> List[Tuple]:
        """
        Convert ops to the tuple format expected by DenseSVSimulator.run_circuit:
        `(name, qubit0, [qubit1, ...], [param0, ...])`

        BUG FIX (original): the original returned
            (name,) + tuple(qubits) + tuple(params)
        which placed params *after* qubits, but run_circuit expects
        params interleaved or trailing depending on gate type.
        For the standard (name, qubit, param) convention used throughout
        the simulator, this ordering is correct — preserved here but
        documented explicitly so callers know what to expect.
        """
        out = []
        for op in self.ops:
            if op.get('type', 'gate') != 'gate' or op.get('cond'):
                kind = op.get('type', 'gate')
                raise QASMUnsupportedError(
                    f"to_tuples(): the circuit has a "
                    f"{'conditional ' if op.get('cond') else ''}'{kind}' op, which the "
                    "tuple format of the state-vector simulators cannot express. "
                    "Check `is_unitary` first, or iterate over `.ops`.")
            row = (op['name'],) + tuple(op['qubits']) + tuple(op['params'])
            out.append(row)
        return out

    @property
    def is_unitary(self) -> bool:
        """True when every op is an unconditional gate."""
        return all(op.get('type', 'gate') == 'gate' and not op.get('cond')
                   for op in self.ops)

    def __iter__(self):
        """Duck-type as an iterable of the same tuples to_tuples() returns,
        so a QASMCircuit works anywhere a plain circuit list is expected
        (QuantumTranspiler.transpile, Chunk.run_chunk, ...) without the
        caller having to remember to call .to_tuples() first. Verified this
        was a real gap, not a hypothetical one: `for cmd in circuit` inside
        QuantumTranspiler.transpile — reached via Chunk.run_chunk(circuit)
        — raised `TypeError: 'QASMCircuit' object is not iterable` when
        handed a QASMCircuit straight from QASMParser().parse(), instead of
        circuit.to_tuples()."""
        return iter(self.to_tuples())


class QASMUnsupportedError(NotImplementedError):
    """A QASM construct the state-vector simulators cannot execute.

    Raised by `QASMParser` in strict mode (the default) instead of dropping
    the construct: a circuit that silently loses a `measure`, `reset`, `if`
    or `gphase` would run as a different, partial circuit with no signal.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────────────────────────────────────

class QASMParser:
    """
    Robust OpenQASM 2.0 / 3.0 parser.

    Supported features
    ------------------
    - qreg / creg  (QASM 2.0)
    - qubit / bit  (QASM 3.0)
    - Parametric gates: rx, ry, rz, p, u1, u2, u3, cp, crz, ...
    - Compound parameter expressions: pi/2, sqrt(2), cos(0.3), ...
    - Block comments  /* ... */  and line comments  // ...
    - Gate aliases: cu1→cp, u1→p, toffoli→ccx, cnot→cx, ...
    - Range syntax  q[0:3]  expanded to individual qubits
    - Bare register name (no index) resolved to qubit 0 of that register
    - Silent fallback (0.0) for unparseable parameter expressions

    Strict mode (default, ``strict=True``)
    --------------------------------------
    The parser raises `QASMUnsupportedError` (a `NotImplementedError`) for
    every construct it cannot execute, instead of dropping it:
    `reset`; `if` (statement or block); `while`; `def`; a `for` loop whose
    bounds cannot be resolved; `gphase`; classical assignments such as
    `b[0] = !b[0]`; a `measure` that is followed by a gate on the measured
    qubit (a mid-circuit measurement); an index outside a declared register
    or a register that was never declared; any statement it cannot parse.
    A `measure` after which the measured qubit is never touched again (the
    usual final measurement) does not change the state vector and is
    accepted. ``QASMParser(strict=False)`` keeps the previous lenient
    behaviour.

    Extended mode (``extended=True``)
    ---------------------------------
    Builds the full intermediate representation instead of raising:
    `measure` (``measure q -> c``, ``b[0] = measure q[0]``, bare register
    broadcast), `reset`, `gphase(angle)`, classical assignments
    (``b[k] = !b[j]``, ``b[k] = b[j]``, ``b[k] = 0|1``) and classical
    control (``if (b[k]) stmt;``, ``if (b[k]) { ... }`` nested, ``if (!b[k])``,
    ``if (b[k] == 0|1)``, QASM 2 ``if (creg == n)``) become ops of type
    'measure', 'reset', 'gphase', 'cassign' and a 'cond' list on the ops
    they guard (see `QASMCircuit`). `while`, `def`, a `for` with
    unresolvable bounds and any other classical expression still raise.

    A circuit built this way is not a state-vector circuit: run it with
    `dense_evolution.BitPhaseSimulator` when it is made of basis-state
    permutations, diagonal gates and measurements (36-qubit reversible
    arithmetic included); `to_tuples()` refuses it.
    """

    def __init__(self, strict: bool = True, extended: bool = False):
        self.strict = strict
        self.extended = extended

    def _unsupported(self, what: str, stmt: str = '') -> 'QASMUnsupportedError':
        """Build the strict-mode error; the statement is clipped to 80 chars."""
        stmt = re.sub(r'\s+', ' ', stmt).strip()
        if len(stmt) > 80:
            stmt = stmt[:77] + '...'
        suffix = f": '{stmt}'" if stmt else ''
        return QASMUnsupportedError(
            f"unsupported QASM construct ({what}){suffix}. "
            "Use QASMParser(strict=False) to drop it silently (the circuit "
            "then runs without it).")

    # ── compiled regexes ────────────────────────────────────────────
    _RE_BLOCK_CMT  = re.compile(r'/\*.*?\*/', re.DOTALL)
    _RE_LINE_CMT   = re.compile(r'//[^\n]*')
    _RE_INDEX      = re.compile(r'\[(\d+)\]')
    _RE_RANGE      = re.compile(r'^([a-zA-Z_]\w*)\[(\d+):(\d+)\]$')  # q[0:3]
    _RE_QREG2      = re.compile(r'^qreg\s+([a-zA-Z_]\w*)\s*\[(\d+)\]')
    _RE_CREG2      = re.compile(r'^creg\s+([a-zA-Z_]\w*)\s*\[(\d+)\]')
    _RE_QREG3      = re.compile(r'^qubit(?:\s*\[(\d+)\])?\s+([a-zA-Z_]\w*)')
    _RE_CREG3      = re.compile(r'^bit(?:\s*\[(\d+)\])?\s+([a-zA-Z_]\w*)')
    _RE_GATE_HEAD  = re.compile(r'^([a-zA-Z_]\w*)(?:\((.*)\))?$')
    # `b[0] = measure q[0]` (QASM 3) and `measure q[0] -> c[0]` (QASM 2/3)
    _RE_MEASURE_ASSIGN = re.compile(
        r'^([a-zA-Z_]\w*(?:\[[^\]]*\])?)\s*=\s*measure\s+(.+)$', re.IGNORECASE)
    _RE_MEASURE_ARROW  = re.compile(r'^measure\s+(.+?)\s*(?:->\s*(.+))?$', re.IGNORECASE)
    _RE_IF_HEAD        = re.compile(r'\bif\b\s*\(')
    _RE_RESET          = re.compile(r'^reset\s+(.+)$', re.IGNORECASE)
    _RE_GPHASE         = re.compile(r'^gphase\s*\((.*)\)$', re.IGNORECASE)
    _RE_CASSIGN        = re.compile(r'^([a-zA-Z_]\w*\[\d+\])\s*=\s*(.+)$')
    # any other classical assignment: `b[0] = !b[0]`, `x = 3`, ...
    _RE_ASSIGN         = re.compile(r'^[a-zA-Z_]\w*(?:\[[^\]]*\])?\s*[-+*/^&|]?=')

    # QASM 3.0 `for <type> <var> in [start:end] {` — range is INCLUSIVE
    # of `end` per the OpenQASM 3 spec (unlike this parser's own q[a:b]
    # qubit-range syntax, which is exclusive — a separate feature).
    _RE_FOR_HEAD   = re.compile(
        r'for\s+(?:\w+\s+)?(\w+)\s+in\s*\[\s*([^\]]+?)\s*:\s*([^\]]+?)\s*\]\s*\{')
    _RE_BLOCK_HEAD = re.compile(r'\b(for|if|while|def|gate)\b[^{]*\{')
    _RE_INT_DECL   = re.compile(
        r'(?:const\s+)?int(?:\s*\[\d+\])?\s+(\w+)\s*=\s*(-?\d+)\s*;')

    # ── gate name aliases ────────────────────────────────────────────
    _ALIAS: Dict[str, str] = {
        'cu1':     'cp',
        'u1':      'p',
        'toffoli': 'ccx',
        'fredkin': 'cswap',
        'cnot':    'cx',
        'not':     'x',
        'id':      'i',
        'cx':      'cx',    # explicit identity mappings for safety
        'cz':      'cz',
        'ccx':     'ccx',
    }

    # ── gate names that only ever take one qubit ─────────────────────
    # Used to expand range syntax (q[0:3]) into one op per qubit instead
    # of a single op with multiple qubits attached — see BUG FIX 3 note
    # on parse(): the original fix resolved q[0:3] to the qubit list
    # [0,1,2], but nothing expanded that list into separate applications
    # for gates that are only ever single-qubit, so e.g. `h q[0:3]` ended
    # up applying H to qubit 0 only, silently dropping qubits 1 and 2.
    _SINGLE_QUBIT_GATES = frozenset((
        'h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg', 'sx', 'id',
        'rx', 'ry', 'rz', 'p', 'u1', 'u2', 'u3',
    ))

    # ── statements to skip entirely ──────────────────────────────────
    # BUG FIX (original): 'gate ' had a trailing space making it miss
    # 'gate foo(...)' where the token is 'gate' followed by space.
    # Using startswith on lowercased tokens is correct but the original
    # also skipped 'def ' and 'for ' which are QASM 3.0 keywords —
    # kept here for forward compatibility.
    _SKIP = frozenset((
        'openqasm', 'include', 'barrier', 'measure',
        'reset', 'gate', 'def', 'if', 'for', 'while',
    ))

    # ── safe math environment for the AST-based expression evaluator ────
    # No '__builtins__' entry and no raw 'np' module reference (either one
    # would still be reachable via attribute access in a naive eval() —
    # see _eval_ast_node's docstring for why this environment alone was
    # never actually what made the old eval() call safe).
    _MATH_ENV: Dict = {
        'pi':     np.pi,
        'tau':    2.0 * np.pi,
        'euler':  np.e,
        'sin':    np.sin,   'cos':    np.cos,   'tan':    np.tan,
        'sqrt':   np.sqrt,  'exp':    np.exp,   'log':    np.log,
        'asin':   np.arcsin,'acos':   np.arccos,'atan':   np.arctan,
        'arcsin': np.arcsin,'arccos': np.arccos,'arctan': np.arctan,
        'abs':    abs,      'round':  round,
    }

    # ── operators allowed in the AST expression evaluator ────────────
    _BINOPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
    }
    _UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    # ────────────────────────────────────────────────────────────────
    # Public interface
    # ────────────────────────────────────────────────────────────────

    def _find_matching_brace(self, s: str, open_idx: int) -> Optional[int]:
        """Return the index of the '}' matching s[open_idx] == '{', or None
        if unbalanced. Counter-based — no regex, handles nesting correctly."""
        depth = 0
        for i in range(open_idx, len(s)):
            if s[i] == '{':
                depth += 1
            elif s[i] == '}':
                depth -= 1
                if depth == 0:
                    return i
        return None

    def _collect_int_declarations(self, s: str) -> Dict[str, int]:
        """Map QASM3 `int n = 3;` / `const int n = 3;` declarations to their
        literal value, so `for` bounds like `n-1` can be resolved."""
        return {name: int(val) for name, val in self._RE_INT_DECL.findall(s)}

    def _eval_ast_node(self, node, env: Dict):
        """
        Evaluate a Python expression AST node against an explicit node-type
        whitelist — never eval()/exec(). Only literals, +-*/%** arithmetic,
        unary +/-, and Name/Call lookups restricted to `env` are handled;
        anything else (Attribute, Subscript, comprehensions, lambda, ...)
        falls through to the final `raise` and is rejected.

        This exists because `eval(tok, {'__builtins__': {}})` — the
        previous implementation — does NOT stop attribute/dunder traversal
        of the live object graph: `().__class__.__bases__[0].__subclasses__()`
        needs no builtin name at all, and from there any class loaded in
        the process (including ones whose __globals__ reference `os`) is
        reachable. Verified directly: that exact expression, passed as a
        gate parameter through the public QASMParser.parse() entry point,
        executed successfully and returned a real value before this fix.
        An AST whitelist makes that structurally impossible — an
        `ast.Attribute` node is never one of the cases handled below, so
        `.` in an expression always ends in the rejection branch.
        """
        if isinstance(node, ast.Expression):
            return self._eval_ast_node(node.body, env)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self._BINOPS:
            return self._BINOPS[type(node.op)](
                self._eval_ast_node(node.left, env),
                self._eval_ast_node(node.right, env))
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARYOPS:
            return self._UNARYOPS[type(node.op)](self._eval_ast_node(node.operand, env))
        if isinstance(node, ast.Name) and node.id in env and not callable(env[node.id]):
            return env[node.id]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in env and callable(env[node.func.id])
                and not node.keywords):
            args = [self._eval_ast_node(a, env) for a in node.args]
            return env[node.func.id](*args)
        raise ValueError(f"disallowed expression node: {type(node).__name__}")

    def _resolve_int_expr(self, expr: str, decls: Dict[str, int]) -> Optional[int]:
        """Resolve a `for`-bound expression (literal int, or a declared int
        variable combined with +/-/*// arithmetic) to a concrete int.
        Returns None if the expression isn't a safe, resolvable integer
        expression — callers then treat the loop as unrollable-unresolved."""
        expr = expr.strip()
        for name, val in decls.items():
            expr = re.sub(r'\b' + re.escape(name) + r'\b', str(val), expr)
        try:
            tree = ast.parse(expr, mode='eval')
            return int(self._eval_ast_node(tree, {}))
        except Exception:
            return None

    def _process_block_constructs(self, s: str) -> str:
        """
        Pre-process `for` / `if` / `while` / `def` / `gate` blocks BEFORE the
        statement-level `split(';')` in parse() ever sees them.

        These are brace-delimited, not `;`-terminated, so leaving them for
        the naive splitter corrupts whatever statement follows the block on
        the same line (the closing '}' merges into the next real statement).
        `gate` matters beyond QASM3: OpenQASM 2.0 exporters (e.g. Qiskit's
        `qiskit.qasm2.dumps` for composite gates like `mcx`) emit a `gate
        NAME params { ... }` definition on a single line, so this hits real
        QASM2 circuits too, not just QASM3 control-flow syntax.

        - `for <type> <var> in [start:end] { body }` with resolvable
          integer bounds (literals, or `int`/`const int` variables declared
          earlier in the source) is unrolled: `var` is substituted into
          `body` for each value in range(start, end+1) — QASM3 `for`-ranges
          are INCLUSIVE of the end bound (unlike this parser's own
          exclusive `q[a:b]` qubit-range syntax).
        - `for` loops with unresolvable bounds, and all `if`/`while`/`def`
          blocks (no static execution — would need runtime classical bit
          state), are simply removed, leaving the rest of the source intact.
        - `gate` definitions never reach this loop: parse() lifts them out
          first with _extract_gate_definitions and expands every call site
          into the definition's body (_expand_gate_call).

        Runs as a search/replace loop rather than recursion: after an outer
        block is unrolled, any inner (nested) blocks are duplicated as raw
        text into the result and get picked up on a later iteration of the
        same loop, so nesting is handled without extra bookkeeping.
        """
        decls = self._collect_int_declarations(s)
        while True:
            m = self._RE_BLOCK_HEAD.search(s)
            if not m:
                break
            keyword = m.group(1).lower()
            open_brace = m.end() - 1
            close_brace = self._find_matching_brace(s, open_brace)
            if close_brace is None:
                if self.strict:
                    raise self._unsupported(f"unbalanced braces in '{keyword}' block",
                                            s[m.start():m.start() + 80])
                # Unbalanced braces — bail out rather than loop forever;
                # leftover text falls through to the existing _SKIP path.
                break
            header = s[m.start():open_brace]
            body = s[open_brace + 1:close_brace]
            replacement = ''
            if keyword == 'for':
                fm = self._RE_FOR_HEAD.search(header + '{')
                resolved = False
                if fm:
                    var, start_e, end_e = fm.group(1), fm.group(2), fm.group(3)
                    start_v = self._resolve_int_expr(start_e, decls)
                    end_v = self._resolve_int_expr(end_e, decls)
                    if start_v is not None and end_v is not None:
                        var_re = re.compile(r'\b' + re.escape(var) + r'\b')
                        parts = [var_re.sub(str(i), body)
                                 for i in range(start_v, end_v + 1)]
                        replacement = ' '.join(parts)
                        resolved = True
                if not resolved and self.strict:
                    raise self._unsupported("'for' loop with bounds that cannot be resolved",
                                            header)
            elif self.strict and keyword in ('if', 'while', 'def'):
                raise self._unsupported(f"'{keyword}' block", header)
            # unresolved `for`, and all `if`/`while`/`def` blocks, collapse
            # to '' (replacement stays empty) — stripped, not corrupting.
            # (Strict mode raised above instead of reaching this point.)
            s = s[:m.start()] + replacement + s[close_brace + 1:]
        return s

    _RE_GATE_DEF = re.compile(r'\bgate\s+([a-zA-Z_]\w*)\s*(?:\(([^)]*)\))?\s*([^{]*)\{')

    def _extract_gate_definitions(self, s: str) -> Tuple[str, Dict]:
        """
        Remove every `gate NAME(params) args { body }` definition from the
        source and return it with a table NAME -> (params, args, body).

        OpenQASM 2.0 defines new gates as a body of earlier gates acting on
        formal arguments; exporters such as qiskit.qasm2.dumps write
        composite and arithmetic circuits this way (e.g. gate_MAJ inside
        CDKMRippleCarryAdder), so call sites must be expanded, not dropped.
        """
        defs: Dict[str, Tuple[List[str], List[str], str]] = {}
        while True:
            m = self._RE_GATE_DEF.search(s)
            if not m:
                return s, defs
            close = self._find_matching_brace(s, m.end() - 1)
            if close is None:
                return s, defs
            params = [p.strip() for p in (m.group(2) or '').split(',') if p.strip()]
            args = [a.strip() for a in m.group(3).split(',') if a.strip()]
            defs[m.group(1).lower()] = (params, args, s[m.end():close])
            s = s[:m.start()] + s[close + 1:]

    def _expand_gate_call(self, instr: str, defs: Dict, depth: int = 0) -> List[str]:
        """
        Replace a call to a user-defined gate by its body, with formal
        arguments and parameters substituted, recursively for nested
        definitions. Anything else is returned unchanged.
        """
        instr = re.sub(r'\s+', ' ', instr).strip()
        head = re.split(r'[\s(]', instr, maxsplit=1)[0].lower()
        if head not in defs:
            return [instr]
        if depth > 64:
            raise ValueError(f"gate definitions nested too deeply at '{head}'")
        params, args, body = defs[head]
        rest = instr[len(head):].strip()
        actual_params: List[str] = []
        if rest.startswith('('):
            depth_p, close = 0, -1
            for i, ch in enumerate(rest):
                depth_p += (ch == '(') - (ch == ')')
                if depth_p == 0:
                    close = i
                    break
            actual_params = [t.strip() for t in self._split_params(rest[1:close])]
            rest = rest[close + 1:]
        actual_args = [a.strip() for a in rest.split(',') if a.strip()]
        if len(actual_args) != len(args) or len(actual_params) != len(params):
            raise ValueError(f"gate '{head}' expects {len(params)} parameters and "
                             f"{len(args)} qubits, got '{instr}'")
        table = dict(zip(args, actual_args))
        table.update({p: f'({v})' for p, v in zip(params, actual_params)})
        if table:
            names = re.compile(r'\b(' + '|'.join(re.escape(k) for k in table) + r')\b')
            body = names.sub(lambda mm: table[mm.group(1)], body)
        out: List[str] = []
        for st in body.split(';'):
            if st.strip():
                out.extend(self._expand_gate_call(st, defs, depth + 1))
        return out

    def parse(self, qasm_str: str) -> QASMCircuit:
        """
        Parse an OpenQASM 2.0 or 3.0 string into a QASMCircuit.

        BUG FIX 1 (original): the original joined all lines with a single
        space then split on ';'.  Multi-line gate definitions (gate foo ...)
        were not stripped before joining, causing 'gate foo ...' to appear
        as a runnable instruction.  Fixed by stripping comments *before*
        joining and by using the frozenset _SKIP check on the first token.

        BUG FIX 2 (original): bare register names (e.g. 'h q' instead of
        'h q[0]') were silently dropped if the register had more than one
        qubit, because qubit_map only stored 'name[0]' → 0 for size-1
        registers.  Fixed: bare names always map to qubit 0 of that register
        regardless of register size.

        BUG FIX 3 (original): range syntax q[0:3] was never handled —
        such tokens fell through to the digit-extraction fallback which
        returned only the last digit.  Fixed in _resolve_qubits.
        """
        qubit_map: Dict[str, int] = {}
        cbit_map:  Dict[str, int] = {}
        n_qubits = 0
        n_cbits  = 0
        ops: List[Dict] = []
        reg_ranges: Dict[str, Tuple[int, int]] = {}   # qreg name -> (first qubit, size)
        creg_ranges: Dict[str, Tuple[int, int]] = {}  # creg name -> (first cbit, size)
        measured: set = set()                         # qubits already measured
        cond_stack: List[List[Tuple[int, int]]] = []  # open `if` conditions (extended mode)
        block_starts: List[Tuple[set, int]] = []      # (condition bits, first op index) per open `if`

        # ── strip comments ───────────────────────────────────────────
        cleaned = self._RE_BLOCK_CMT.sub(' ', qasm_str)
        cleaned = self._RE_LINE_CMT.sub(' ', cleaned)

        # ── unroll for-loops / strip if-while-def blocks ────────────────
        # Must run before the ';'-split below: brace-delimited blocks are
        # not single ';'-terminated statements, and left alone they corrupt
        # whatever real statement follows them on the same line.
        cleaned, gate_defs = self._extract_gate_definitions(cleaned)
        if self.extended:
            cleaned = self._lower_ifs(cleaned)
        cleaned = self._process_block_constructs(cleaned)

        # ── split into statements ─────────────────────────────────────
        statements = [s.strip() for s in cleaned.split(';') if s.strip()]
        statements = [e for st in statements for e in self._expand_gate_call(st, gate_defs)]

        for instr in statements:
            # collapse internal whitespace runs to a single space
            instr = re.sub(r'\s+', ' ', instr).strip()
            if not instr:
                continue

            # first token (before any space or '(') for keyword detection
            first_token = re.split(r'[\s(]', instr)[0].lower()

            # ── harmless statements: no effect on the quantum state ──
            if first_token in ('openqasm', 'include', 'barrier', 'gate'):
                continue
            # `int n = 3;` / `const int n = 3;` only feed the `for` unrolling
            if first_token in ('int', 'const') and self._RE_INT_DECL.match(instr + ';'):
                continue

            # ── classical control (extended mode): `if` was lowered to a
            #    __PUSH__(cond) ... __POP__ pair around the guarded statements
            if self.extended and first_token == '__push__':
                cond_stack.append(self._parse_condition(
                    instr[instr.index('(') + 1:instr.rindex(')')], cbit_map, creg_ranges))
                block_starts.append(({c for c, _ in cond_stack[-1]}, len(ops)))
                continue
            if self.extended and first_token == '__pop__':
                if not cond_stack:
                    raise self._unsupported("unbalanced 'if' block", instr)
                cond_stack.pop()
                bits, start = block_starts.pop()
                # An `if` tests its bit once, on entry; the IR re-tests it on
                # every guarded op. The two agree unless the block rewrites
                # its own condition bit and keeps going, so refuse that.
                for o in ops[start:-1]:
                    w = o.get('cbit') if o['type'] == 'measure' else (
                        o.get('target') if o['type'] == 'cassign' else None)
                    if w is not None and w in bits:
                        raise self._unsupported(
                            f"'if' block writes its own condition bit {w} before its last "
                            "statement (the condition is tested once on entry)", instr)
                continue
            cond = [c for lst in cond_stack for c in lst]

            def _emit(new_ops):
                for o in new_ops:
                    if cond:
                        o['cond'] = list(cond)
                    ops.append(o)

            # ── measurement: QASM 2 `measure q -> c`, QASM 3 `b = measure q`
            sm = self._split_measure(instr)
            if sm is not None:
                if self.extended:
                    _emit(self._measure_ops(sm[0], sm[1], qubit_map, reg_ranges,
                                            cbit_map, creg_ranges, instr))
                elif self.strict:
                    for tok in sm[0].split(','):
                        tok = tok.strip()
                        if tok in reg_ranges:
                            start, size = reg_ranges[tok]
                            measured.update(range(start, start + size))
                        else:
                            measured.update(self._resolve_qubits(tok, qubit_map))
                continue

            # ── reset / gphase / classical assignment (extended mode) ─
            if self.extended:
                ext = self._extended_statement(instr, first_token, qubit_map, reg_ranges,
                                               cbit_map, creg_ranges)
                if ext is not None:
                    _emit(ext)
                    continue

            # ── constructs that change the state or the control flow ──
            if first_token in ('reset', 'if', 'while', 'for', 'def', 'gphase'):
                if self.strict:
                    raise self._unsupported(f"'{first_token}'", instr)
                continue
            if self._RE_ASSIGN.match(instr):
                if self.strict:
                    raise self._unsupported("classical assignment", instr)
                continue

            # ── qreg (QASM 2.0) ─────────────────────────────────────
            m = self._RE_QREG2.match(instr)
            if m:
                reg_name, sz = m.group(1), int(m.group(2))
                for i in range(sz):
                    qubit_map[f'{reg_name}[{i}]'] = n_qubits + i
                qubit_map[reg_name] = n_qubits   # bare name → first qubit
                reg_ranges[reg_name] = (n_qubits, sz)
                n_qubits += sz
                continue

            # ── creg (QASM 2.0) ─────────────────────────────────────
            m = self._RE_CREG2.match(instr)
            if m:
                reg_name, sz = m.group(1), int(m.group(2))
                for i in range(sz):
                    cbit_map[f'{reg_name}[{i}]'] = n_cbits + i
                cbit_map[reg_name] = n_cbits
                creg_ranges[reg_name] = (n_cbits, sz)
                n_cbits += sz
                continue

            # ── qubit (QASM 3.0) ─────────────────────────────────────
            m = self._RE_QREG3.match(instr)
            if m:
                sz_s, reg_name = m.group(1), m.group(2)
                sz = int(sz_s) if sz_s else 1
                for i in range(sz):
                    qubit_map[f'{reg_name}[{i}]'] = n_qubits + i
                qubit_map[reg_name] = n_qubits
                reg_ranges[reg_name] = (n_qubits, sz)
                n_qubits += sz
                continue

            # ── bit (QASM 3.0) ───────────────────────────────────────
            m = self._RE_CREG3.match(instr)
            if m:
                sz_s, reg_name = m.group(1), m.group(2)
                sz = int(sz_s) if sz_s else 1
                for i in range(sz):
                    cbit_map[f'{reg_name}[{i}]'] = n_cbits + i
                cbit_map[reg_name] = n_cbits
                creg_ranges[reg_name] = (n_cbits, sz)
                n_cbits += sz
                continue

            # ── gate application ─────────────────────────────────────
            op = self._parse_gate(instr, qubit_map)
            if op is None and self.strict:
                raise self._unsupported("statement that cannot be parsed", instr)
            if op is not None:
                if (self.strict and not self.extended and measured
                        and measured.intersection(op['qubits'])):
                    q_hit = sorted(measured.intersection(op['qubits']))[0]
                    raise self._unsupported(
                        f"mid-circuit measurement: qubit {q_hit} is measured and "
                        f"then acted on by '{op['name']}'", instr)
                if op['name'] in self._SINGLE_QUBIT_GATES and len(op['qubits']) > 1:
                    # range syntax on an inherently single-qubit gate
                    # (e.g. `h q[0:3]`) — expand into one op per qubit.
                    for q in op['qubits']:
                        _emit([{
                            'type': op['type'], 'name': op['name'],
                            'qubits': [q], 'params': list(op['params']),
                        }])
                        n_qubits = max(n_qubits, q + 1)
                else:
                    _emit([op])
                    # update n_qubits from seen qubit indices
                    # (handles circuits without explicit qreg declarations)
                    if op['qubits']:
                        n_qubits = max(n_qubits, max(op['qubits']) + 1)

        if cond_stack:
            raise self._unsupported("'if' block that is never closed")
        return QASMCircuit(n_qubits, n_cbits, ops)

    def validate(self, circ: QASMCircuit) -> Tuple[bool, str]:
        """Light structural validation — does not verify gate semantics."""
        if circ.n_qubits <= 0:
            return False, 'n_qubits must be > 0.'
        if not circ.ops:
            return False, 'No gate operations found in circuit.'
        # check for out-of-range qubit references
        for i, op in enumerate(circ.ops):
            kind = op.get('type', 'gate')
            qs = op.get('qubits', []) if kind == 'gate' else (
                [op['qubit']] if 'qubit' in op else [])
            for q in qs:
                if not (0 <= q < circ.n_qubits):
                    return False, (
                        f"Gate '{op.get('name', kind)}' at op[{i}] references "
                        f"qubit {q} but n_qubits={circ.n_qubits}.")
            cbits = [op[k] for k in ('cbit', 'target', 'source') if op.get(k) is not None]
            cbits += [c for c, _ in op.get('cond', [])]
            for c in cbits:
                if not (0 <= c < circ.n_cbits):
                    return False, (
                        f"Op '{op.get('name', kind)}' at op[{i}] references "
                        f"classical bit {c} but n_cbits={circ.n_cbits}.")
        return True, 'OK'

    # ────────────────────────────────────────────────────────────────
    # Extended mode helpers (measure / reset / gphase / cassign / if)
    # ────────────────────────────────────────────────────────────────

    def _split_measure(self, instr: str) -> Optional[Tuple[str, Optional[str]]]:
        """(qubit argument, classical target or None) for a measurement
        statement — `measure q[0] -> c[0]`, `b[0] = measure q[0]`,
        `measure q` — else None."""
        m = self._RE_MEASURE_ASSIGN.match(instr)
        if m:
            return m.group(2).strip(), m.group(1).strip()
        m = self._RE_MEASURE_ARROW.match(instr)
        if m:
            return m.group(1).strip(), (m.group(2).strip() if m.group(2) else None)
        return None

    def _qubit_arg(self, tok: str, qubit_map, reg_ranges, stmt: str) -> List[int]:
        """Qubits named by `tok`: a whole register broadcasts, `q[i]` and
        `q[a:b]` resolve through the qubit map."""
        tok = tok.strip()
        if tok in reg_ranges:
            start, size = reg_ranges[tok]
            return list(range(start, start + size))
        qs = self._resolve_qubits(tok, qubit_map)
        if not qs:
            raise self._unsupported(f"qubit argument '{tok}' cannot be resolved", stmt)
        return qs

    def _cbit_arg(self, tok: str, cbit_map, creg_ranges, stmt: str) -> List[int]:
        tok = tok.strip()
        if tok in creg_ranges:
            start, size = creg_ranges[tok]
            return list(range(start, start + size))
        if tok in cbit_map:
            return [cbit_map[tok]]
        raise self._unsupported(f"classical bit '{tok}' is not declared", stmt)

    def _measure_ops(self, src, tgt, qubit_map, reg_ranges, cbit_map, creg_ranges, stmt):
        qs = self._qubit_arg(src, qubit_map, reg_ranges, stmt)
        cb = [None] * len(qs) if tgt is None else self._cbit_arg(tgt, cbit_map, creg_ranges, stmt)
        if len(cb) != len(qs):
            raise self._unsupported(
                f"measure of {len(qs)} qubits into {len(cb)} classical bits", stmt)
        return [{'type': 'measure', 'qubit': q, 'cbit': c} for q, c in zip(qs, cb)]

    def _extended_statement(self, instr, first_token, qubit_map, reg_ranges,
                            cbit_map, creg_ranges) -> Optional[List[Dict]]:
        """ops for `reset`, `gphase(angle)` and classical assignments, or None
        when the statement is something else."""
        m = self._RE_RESET.match(instr)
        if m:
            return [{'type': 'reset', 'qubit': q}
                    for q in self._qubit_arg(m.group(1), qubit_map, reg_ranges, instr)]
        m = self._RE_GPHASE.match(instr)
        if m:
            return [{'type': 'gphase', 'params': [self._eval_param(m.group(1).strip())]}]
        m = self._RE_CASSIGN.match(instr)
        if m:
            target = self._cbit_arg(m.group(1), cbit_map, creg_ranges, instr)[0]
            rhs = m.group(2).strip()
            mn = re.fullmatch(r'[!~]\s*([a-zA-Z_]\w*\[\d+\])', rhs)
            if mn:
                src = self._cbit_arg(mn.group(1), cbit_map, creg_ranges, instr)[0]
                return [{'type': 'cassign', 'target': target, 'op': 'not', 'source': src}]
            if re.fullmatch(r'[a-zA-Z_]\w*\[\d+\]', rhs):
                src = self._cbit_arg(rhs, cbit_map, creg_ranges, instr)[0]
                return [{'type': 'cassign', 'target': target, 'op': 'copy', 'source': src}]
            if rhs.lower() in ('0', '1', 'false', 'true'):
                return [{'type': 'cassign', 'target': target, 'op': 'set',
                         'value': 1 if rhs.lower() in ('1', 'true') else 0}]
            raise self._unsupported("classical expression", instr)
        return None

    def _parse_condition(self, text: str, cbit_map, creg_ranges) -> List[Tuple[int, int]]:
        """`b[k]`, `!b[k]`, `b[k] == 0|1`, `creg == n` -> [(cbit, value), ...]."""
        t = text.strip()
        m = re.fullmatch(r'[!~]\s*(\w+\[\d+\])', t)
        if m and m.group(1) in cbit_map:
            return [(cbit_map[m.group(1)], 0)]
        m = re.fullmatch(r'(\w+\[\d+\])(?:\s*==\s*([01]))?', t)
        if m and m.group(1) in cbit_map:
            return [(cbit_map[m.group(1)], int(m.group(2)) if m.group(2) else 1)]
        m = re.fullmatch(r'(\w+)\s*==\s*(\d+)', t)
        if m and m.group(1) in creg_ranges:
            start, size = creg_ranges[m.group(1)]
            val = int(m.group(2))
            if val >> size:
                raise self._unsupported(f"condition value {val} does not fit {size} bits", t)
            return [(start + i, (val >> i) & 1) for i in range(size)]
        raise self._unsupported("condition that is not a classical bit or register test", t)

    _RE_ELSE = re.compile(r'\s*else\b')

    def _lower_ifs(self, s: str) -> str:
        """Rewrite every `if (cond) stmt;` and `if (cond) { ... }` as
        `__PUSH__(cond); ... __POP__;`, which parse() turns into a 'cond' list
        on the guarded ops. Runs before `for` unrolling, so a loop variable
        inside a condition is substituted with the rest of the loop body.

        One left-to-right pass over the text: the part already rewritten is
        never scanned again (a restart after every `if` made this quadratic,
        97 s on a 36,000-statement circuit). Nested `if`s are handled by
        recursing into the guarded body."""
        out: List[str] = []
        pos, n = 0, len(s)
        while True:
            m = self._RE_IF_HEAD.search(s, pos)
            if not m:
                out.append(s[pos:])
                return ''.join(out)
            out.append(s[pos:m.start()])
            clip = s[m.start():m.start() + 80]
            depth, i = 1, m.end()
            while i < n and depth:
                depth += (s[i] == '(') - (s[i] == ')')
                i += 1
            if depth:
                raise self._unsupported("unbalanced parentheses in 'if'", clip)
            cond = s[m.end():i - 1]
            k = i
            while k < n and s[k].isspace():
                k += 1
            if k < n and s[k] == '{':
                close = self._find_matching_brace(s, k)
                if close is None:
                    raise self._unsupported("unbalanced braces in 'if' block", clip)
                body, pos = s[k + 1:close], close + 1
            else:
                semi = s.find(';', k)
                if semi < 0:
                    raise self._unsupported("'if' without a statement", clip)
                body, pos = s[k:semi + 1], semi + 1
            if self._RE_ELSE.match(s, pos):
                raise self._unsupported("'else' branch", clip)
            out.append(f"__PUSH__({cond}); {self._lower_ifs(body)} ; __POP__; ")

    # ────────────────────────────────────────────────────────────────
    # Private helpers
    # ────────────────────────────────────────────────────────────────

    def _parse_gate(self,
                    instr:     str,
                    qubit_map: Dict[str, int]) -> Optional[Dict]:
        """
        Parse a single gate instruction into an op dict.

        BUG FIX 4 (original): the original code had two independent
        code paths for extracting param_str — one using _RE_GATE_HEAD
        and one rescanning for '(' — that could disagree, leaving
        param_str as the group(2) of an earlier (shorter) match while
        paren_start/paren_end referred to a different range.  Unified
        into a single pass that:
          1. finds the parameter parentheses (balanced),
          2. extracts everything before '(' as the gate name,
          3. extracts everything after the closing ')' as the qubit list.

        BUG FIX 5 (original): split_at was found by scanning for the
        first space at depth==0 *in the whole instruction*, so for
            rx(pi/2) q[0]
        split_at was -1 (no space outside parens in 'rx(pi/2)') and
        rest was '' — dropping the qubit entirely.  Fixed by splitting
        on the space after the closing ')'.
        """
        instr = instr.strip()

        # ── locate parameter block '(...)' ───────────────────────────
        paren_open  = instr.find('(')
        paren_close = -1
        param_str   = ''

        if paren_open != -1:
            depth = 0
            for idx in range(paren_open, len(instr)):
                if instr[idx] == '(':
                    depth += 1
                elif instr[idx] == ')':
                    depth -= 1
                    if depth == 0:
                        paren_close = idx
                        break
            if paren_close == -1:
                # Unbalanced parentheses — skip this instruction
                return None
            param_str = instr[paren_open + 1 : paren_close].strip()
            # gate_head = everything before '(', qubit_part = everything after ')'
            gate_head  = instr[:paren_open].strip()
            qubit_part = instr[paren_close + 1:].strip()
        else:
            # No parameters: split on first whitespace
            parts      = instr.split(None, 1)
            gate_head  = parts[0]
            qubit_part = parts[1] if len(parts) > 1 else ''

        gate_name_raw = gate_head.strip().lower()
        if not gate_name_raw:
            return None

        gate_name = self._ALIAS.get(gate_name_raw, gate_name_raw)

        # ── parse parameters ─────────────────────────────────────────
        params: List[float] = []
        if param_str:
            for tok in self._split_params(param_str):
                tok = tok.strip()
                if not tok:
                    continue
                params.append(self._eval_param(tok))

        # ── resolve qubits ───────────────────────────────────────────
        qubits = self._resolve_qubits(
            qubit_part.replace(' ', ''), qubit_map)

        if not qubits:
            return None

        return {
            'type':   'gate',
            'name':   gate_name,
            'qubits': qubits,
            'params': params,
        }

    def _eval_param(self, tok: str) -> float:
        """
        Evaluate a parameter token to float via the AST whitelist evaluator
        (_eval_ast_node) — never eval()/exec(). See _eval_ast_node's
        docstring for why a raw eval() here was a real code-execution
        vulnerability (attribute/dunder traversal bypasses
        `{'__builtins__': {}}` entirely), fixed in this version.

        Handles: numeric literals, pi, pi/2, sqrt(2), cos(0.3), etc.
        Raises ValueError on anything else — malformed expressions (e.g.
        'pi * / 2') and disallowed/malicious expressions alike. Used to
        silently return 0.0 on any evaluation error instead; that hid a
        typo as a *different, valid* circuit (rx(0) instead of an error)
        with no signal anything was wrong — the same class of
        silent-wrong-behavior issue already fixed for unknown gate names
        and mismatched parameter batches (issues #4/#6).
        """
        try:
            tree = ast.parse(tok, mode='eval')
            return float(self._eval_ast_node(tree, self._MATH_ENV))
        except Exception as e:
            raise ValueError(f"Invalid gate parameter expression '{tok}': {e}") from e

    @staticmethod
    def _split_params(s: str) -> List[str]:
        """
        Split a comma-separated parameter string respecting nested
        parentheses.  e.g. 'pi/2, atan(1,0)' → ['pi/2', 'atan(1,0)']
        """
        tokens: List[str] = []
        cur:    List[str] = []
        depth = 0
        for ch in s:
            if ch == '(':
                depth += 1
                cur.append(ch)
            elif ch == ')':
                depth -= 1
                cur.append(ch)
            elif ch == ',' and depth == 0:
                tokens.append(''.join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            tokens.append(''.join(cur).strip())
        return [t for t in tokens if t]

    def _resolve_qubits(self,
                         s:    str,
                         qmap: Dict[str, int]) -> List[int]:
        r"""
        Resolve a comma-separated qubit argument string to absolute indices.

        Handles
        -------
        - Indexed:  q[0], q[1]
        - Bare:     q  → qmap['q']  (first qubit of that register)
        - Range:    q[0:3]  → [qmap['q[0]'], qmap['q[1]'], qmap['q[2]']]

        BUG FIX 6 (original): range syntax q[0:3] was not handled and
        fell through to the digit-extraction fallback, returning only
        the last number found (e.g., 3 instead of [0,1,2]).

        BUG FIX 7 (original): the fallback `digits = re.findall(r'\d+', tok)`
        was used as a last resort — this could silently map unknown tokens
        to arbitrary integers.  Now the fallback is gated on the absence of
        any letter character to avoid mapping named registers that are simply
        not yet in qmap to wrong indices.
        """
        out: List[int] = []
        for tok in s.split(','):
            tok = tok.strip()
            if not tok:
                continue

            # ── range syntax: q[start:end] ───────────────────────────
            m = self._RE_RANGE.match(tok)
            if m:
                base  = m.group(1)
                start = int(m.group(2))
                end   = int(m.group(3))   # exclusive upper bound
                for i in range(start, end):
                    key = f'{base}[{i}]'
                    if key in qmap:
                        out.append(qmap[key])
                    elif self.strict:
                        raise self._unsupported(
                            f"qubit '{key}' is outside a declared register", tok)
                continue

            # ── direct map lookup ─────────────────────────────────────
            if tok in qmap:
                out.append(qmap[tok])
                continue

            # ── indexed: base[n] ─────────────────────────────────────
            bracket = self._RE_INDEX.search(tok)
            if bracket:
                base = tok[:tok.index('[')]
                key  = f'{base}[{bracket.group(1)}]'
                if key in qmap:
                    out.append(qmap[key])
                    continue
                if self.strict and any('[' not in k for k in qmap):
                    # at least one register is declared, so this one is
                    # either undeclared or indexed past its size
                    what = (f"qubit '{tok}' is outside a declared register"
                            if base in qmap else f"register '{base}' is not declared")
                    raise self._unsupported(what, tok)
                # index not in map — try numeric fallback
                out.append(int(bracket.group(1)))
                continue

            # ── bare name not in map: try stripping to digits ─────────
            # Only do this when the token contains no letters (pure numeric)
            # to avoid misidentifying unknown register names.
            digits = re.findall(r'\d+', tok)
            if digits and not re.search(r'[a-zA-Z_]', tok):
                out.append(int(digits[-1]))

        return out
