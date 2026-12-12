"""Gate reduction for circuits in the extended QASM intermediate representation.

Three tools, each independent of the others:

* `cancel_inverse_pairs` -- a provable rewrite. Two identical self-inverse
  gates (X, CX, CCX, CZ, Z, SWAP, CSWAP, H) with nothing in between that
  touches their qubits or rewrites the bits that guard them cancel. No
  simulation is needed and the result is exactly equivalent.
* `greedy_delete` -- an empirical search. Try deleting one op at a time (by
  default every Toffoli-like gate), keep the deletion when a user-supplied
  check still passes. The check decides what "still correct" means.
* `equivalence_check` -- a ready-made check for `greedy_delete`: the reduced
  circuit must leave the same qubit bits and the same global phase as the
  original on a given set of inputs and for several seeds of the random
  X-basis measurement outcomes, run on `BitPhaseSimulator`.
* `exhaustive_equivalence` and `reduce_with_counterexamples` -- the same
  comparison over every input of the problem, and a loop that uses it: delete
  on a sample of inputs, confirm on all of them, add the inputs that failed to
  the sample, repeat until the confirmation passes. A deletion that passes a
  sample can still break an input the sample did not contain; this is the
  step that catches it.

* `toffoli_profile` -- the cost of a circuit as it runs: for every Toffoli-like
  gate, on how many inputs it executes, so that the gates that always run, the
  conditioned ones and the dead ones can be told apart, and the expected
  Toffoli count per shot is the sum of their weights. The static count
  (`toffoli_count`) treats every gate as if it always ran; the profile shows
  how far that is from what the circuit pays.

`circuit_to_qasm3` writes a circuit back as OpenQASM 3 text that
``QASMParser(extended=True)`` reads again to the same ops.

A deletion that passes the check on the inputs it was given is only as good
as those inputs: confirm the final circuit on every input of the problem (the
circuits these tools are meant for have a small input space, so that
confirmation can be exhaustive).

What "equivalent" means here: the same qubit bits and the same global phase
for every input, for the seeds that were run. A circuit with random
measurement outcomes has one run per input and seed, not every combination of
outcomes, so a gate that "never fires" has not fired in the runs that were
made; this is evidence, not a proof. Cancelling inverse pairs is the only
rewrite that is exact by construction.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .parser import QASMCircuit

__all__ = ["cancel_inverse_pairs", "greedy_delete", "equivalence_check",
           "exhaustive_equivalence", "reduce_with_counterexamples",
           "gate_counts", "toffoli_count", "toffoli_profile", "ToffoliProfile",
           "circuit_to_qasm3"]

_SELF_INVERSE = frozenset(('x', 'cx', 'ccx', 'cz', 'z', 'swap', 'cswap', 'h'))
_TOFFOLI_LIKE = ('ccx', 'ccz', 'cswap')


def _ops_of(circuit) -> List[Dict]:
    return list(circuit.ops) if isinstance(circuit, QASMCircuit) else list(circuit)


def _wrap(circuit, ops: List[Dict]):
    if isinstance(circuit, QASMCircuit):
        return QASMCircuit(circuit.n_qubits, circuit.n_cbits, ops)
    return ops


def _qubits_of(op: Dict) -> Tuple[int, ...]:
    kind = op.get('type', 'gate')
    if kind == 'gate':
        return tuple(op['qubits'])
    if kind in ('measure', 'reset'):
        return (op['qubit'],)
    return ()


def _written_bit(op: Dict) -> Optional[int]:
    kind = op.get('type', 'gate')
    if kind == 'measure':
        return op.get('cbit')
    if kind == 'cassign':
        return op['target']
    return None


def _canon(op: Dict):
    """Key under which two ops are the same gate (symmetric gates ignore the
    order of the qubits they are symmetric in)."""
    name, qs = op['name'], tuple(op['qubits'])
    if name in ('cz', 'swap'):
        qs = tuple(sorted(qs))
    elif name == 'ccx':
        qs = (tuple(sorted(qs[:2])), qs[2])
    elif name == 'cswap':
        qs = (qs[0], tuple(sorted(qs[1:])))
    return name, qs, tuple(op.get('cond') or ())


def gate_counts(circuit) -> Counter:
    """Counter of gate names plus the non-gate op types ('measure', ...)."""
    out: Counter = Counter()
    for op in _ops_of(circuit):
        kind = op.get('type', 'gate')
        out[op['name'] if kind == 'gate' else kind] += 1
    return out


def toffoli_count(circuit) -> int:
    """Static number of Toffoli-like gates (ccx, ccz, cswap), counting every
    conditioned op as if it always ran. An ``h; ccx; h`` triple counts once."""
    return sum(1 for op in _ops_of(circuit)
               if op.get('type', 'gate') == 'gate' and op['name'] in _TOFFOLI_LIKE)


# ── profile of the executed cost ────────────────────────────────────────
@dataclass
class ToffoliProfile:
    """Result of `toffoli_profile`.

    ``op_index[k]`` is the position in the circuit of the k-th Toffoli-like gate
    (the ``h`` of an ``h; ccx; h`` triple), ``names[k]`` its name, and
    ``executed[k]`` the number of inputs on which it ran (a gate conditioned on
    a classical bit runs only where the bit holds). ``n_inputs`` is the number
    of inputs profiled.
    """
    n_inputs: int
    op_index: np.ndarray
    names: List[str]
    executed: np.ndarray

    @property
    def static_count(self) -> int:
        """Number of Toffoli-like gates in the circuit, each counted once."""
        return len(self.op_index)

    @property
    def weight(self) -> np.ndarray:
        """Expected executions per shot of every gate, in [0, 1]."""
        return self.executed / self.n_inputs

    @property
    def expected_per_shot(self) -> float:
        """Expected Toffoli-like gates executed per shot (sum of the weights)."""
        return float(self.executed.sum() / self.n_inputs)

    @property
    def always(self) -> np.ndarray:
        """Positions k of the gates that run on every input."""
        return np.flatnonzero(self.executed == self.n_inputs)

    @property
    def dead(self) -> np.ndarray:
        """Positions k of the gates that run on no input."""
        return np.flatnonzero(self.executed == 0)

    @property
    def conditional(self) -> np.ndarray:
        """Positions k of the gates that run on some inputs and not on others."""
        return np.flatnonzero((self.executed > 0) & (self.executed < self.n_inputs))

    def summary(self) -> Dict[str, float]:
        """Counts and expected cost by class: always, conditional, dead."""
        w = self.weight
        return {
            'n_inputs': self.n_inputs,
            'static': self.static_count,
            'expected_per_shot': self.expected_per_shot,
            'always': len(self.always), 'always_weight': float(w[self.always].sum()),
            'conditional': len(self.conditional),
            'conditional_weight': float(w[self.conditional].sum()),
            'dead': len(self.dead),
        }


def toffoli_profile(circuit, n_qubits: int, n_cbits: int,
                    load: Callable[[object, np.ndarray], None],
                    batches: Sequence[np.ndarray], seed: int = 0) -> ToffoliProfile:
    """Run ``circuit`` on every input of ``batches`` and count, for every
    Toffoli-like gate, on how many inputs it executes.

    ``batches`` is a list of 1-D arrays of input values and ``load(sim, values)``
    writes one batch into a `BitPhaseSimulator` (the same convention as
    `exhaustive_equivalence`). A Toffoli-like gate is a ``ccx``, a ``ccz``, a
    ``cswap`` or an ``h; ccx; h`` triple.

    Each input is run once. When the circuit measures in the X basis the
    outcomes are random, so the counts are those of one draw per input (set
    ``seed`` to repeat it): a gate with zero executions did not run in these
    runs, which is evidence that it never runs, not a proof; a gate that runs
    on every input here might skip an outcome that was not drawn.
    """
    from ..backends.bitphase import BitPhaseSimulator

    ops = _ops_of(circuit)
    probe = BitPhaseSimulator(n_qubits, n_cbits, shots=1)
    steps = []
    op_index: List[int] = []
    names: List[str] = []
    i, n = 0, len(ops)
    while i < n:
        op = ops[i]
        is_gate = op.get('type', 'gate') == 'gate'
        width = 3 if (is_gate and op['name'] == 'h') else 1
        prog = probe.compile(ops[i:i + width])
        if is_gate and (op['name'] in _TOFFOLI_LIKE or (
                width == 3 and ops[i + 1].get('type', 'gate') == 'gate'
                and ops[i + 1]['name'] == 'ccx')):
            name = op['name'] if width == 1 else 'h;ccx;h'
            steps.append((prog, len(op_index)))
            op_index.append(i)
            names.append(name)
        else:
            steps.append((prog, -1))
        i += width

    executed = np.zeros(len(op_index), dtype=np.int64)
    total = 0
    for k, values in enumerate(batches):
        values = np.asarray(values)
        sim = BitPhaseSimulator(n_qubits, n_cbits, shots=len(values), seed=seed + k,
                                count_toffoli=True)
        load(sim, values)
        for prog, slot in steps:
            if slot < 0:
                sim._execute(prog)
            else:
                before = sim.toffoli_executed
                sim._execute(prog)
                executed[slot] += sim.toffoli_executed - before
        total += len(values)
    return ToffoliProfile(total, np.asarray(op_index, dtype=np.int64), names, executed)


# ── provable rewrite ────────────────────────────────────────────────────

def _cancel_pass(ops: List[Dict]) -> Tuple[List[Dict], int]:
    out: List[Optional[Dict]] = []
    touch: Dict[int, List[int]] = {}      # qubit -> positions in `out` of the ops touching it
    last_write: Dict[int, int] = {}       # classical bit -> position of its last writer
    removed = 0
    for op in ops:
        qs = _qubits_of(op)
        if op.get('type', 'gate') == 'gate' and op['name'] in _SELF_INVERSE and qs:
            tops = [touch[q][-1] if touch.get(q) else None for q in qs]
            first = tops[0]
            if first is not None and all(t == first for t in tops):
                prev = out[first]
                if (prev is not None and prev.get('type', 'gate') == 'gate'
                        and _canon(prev) == _canon(op)
                        and all(last_write.get(c, -1) < first for c, _ in (op.get('cond') or ()))):
                    out[first] = None
                    for q in qs:
                        touch[q].pop()
                    removed += 2
                    continue
        idx = len(out)
        out.append(op)
        for q in qs:
            touch.setdefault(q, []).append(idx)
        w = _written_bit(op)
        if w is not None:
            last_write[w] = idx
    return [o for o in out if o is not None], removed


def cancel_inverse_pairs(circuit):
    """Remove every pair of identical self-inverse gates that nothing separates.

    The pair must act on the same qubits (symmetric gates in any order), carry
    the same condition, have no op between them that touches one of those
    qubits, and no write to a bit that guards them. Repeats until no pair is
    left (removing a pair can expose another). Returns ``(circuit, n_removed)``;
    the circuit is exactly equivalent to the input.
    """
    ops = _ops_of(circuit)
    total = 0
    while True:
        ops, n = _cancel_pass(ops)
        total += n
        if n == 0:
            return _wrap(circuit, ops), total


# ── empirical deletion ──────────────────────────────────────────────────

def greedy_delete(circuit, check: Callable[[List[Dict]], bool],
                  candidates: Optional[Sequence[int]] = None,
                  kinds: Sequence[str] = _TOFFOLI_LIKE,
                  max_trials: Optional[int] = None,
                  on_trial: Optional[Callable[[int, bool], None]] = None):
    """Try deleting one op at a time; keep each deletion that ``check`` accepts.

    ``check(ops)`` receives the list of ops of the trial circuit and returns
    True when it is still correct. ``candidates`` are indices into the input
    circuit (default: every gate whose name is in ``kinds``), tried in order,
    each against the circuit as reduced so far. ``on_trial(index, accepted)``
    is called after every trial. Returns ``(circuit, accepted_indices,
    n_trials)``; the indices refer to the input circuit.
    """
    ops = _ops_of(circuit)
    if candidates is None:
        candidates = [i for i, o in enumerate(ops)
                      if o.get('type', 'gate') == 'gate' and o['name'] in kinds]
    keep = [True] * len(ops)
    accepted: List[int] = []
    trials = 0
    for i in candidates:
        if max_trials is not None and trials >= max_trials:
            break
        trial = [o for j, o in enumerate(ops) if keep[j] and j != i]
        trials += 1
        ok = bool(check(trial))
        if on_trial is not None:
            on_trial(i, ok)
        if ok:
            keep[i] = False
            accepted.append(i)
    return _wrap(circuit, [o for j, o in enumerate(ops) if keep[j]]), accepted, trials


def equivalence_check(reference, n_qubits: int, n_cbits: int,
                      load: Callable[[object], None], shots: int,
                      seeds: Iterable[int] = (0, 1, 2), phase_tol: float = 1e-12):
    """Build a ``check`` for `greedy_delete`: the trial must leave the same
    qubit bits and the same global phase (within ``phase_tol`` turns) as
    ``reference`` on the inputs ``load`` writes, for every seed.

    ``load(sim)`` writes the inputs into a `BitPhaseSimulator` of ``shots``
    runs, e.g. ``lambda sim: sim.write_register(range(22), xs)``. The seeds
    drive the random outcomes of X-basis measurements; several of them make a
    deletion that is right only for some outcomes fail. A trial that leaves
    the bit-and-phase model (for instance one that strands an ``h``) fails the
    check instead of raising.
    """
    from ..backends.bitphase import BitPhaseModelError, BitPhaseSimulator

    seeds = tuple(seeds)

    def run(ops, seed):
        sim = BitPhaseSimulator(n_qubits, n_cbits, shots=shots, seed=seed)
        load(sim)
        sim.run(ops)
        return sim.qubits, sim.phase_turns

    ref_ops = _ops_of(reference)
    refs = {s: run(ref_ops, s) for s in seeds}

    def check(ops) -> bool:
        for s in seeds:
            try:
                bits, phase = run(ops, s)
            except BitPhaseModelError:
                return False
            ref_bits, ref_phase = refs[s]
            if not np.array_equal(bits, ref_bits):
                return False
            if np.any(np.abs((phase - ref_phase + 0.5) % 1.0 - 0.5) > phase_tol):
                return False
        return True

    check.reference_runs = refs
    return check


def exhaustive_equivalence(reference, n_qubits: int, n_cbits: int,
                           load: Callable[[object, np.ndarray], None],
                           batches: Sequence[np.ndarray], seed: int = 0,
                           phase_tol: float = 1e-12):
    """Compare a trial circuit with ``reference`` on every input.

    ``batches`` is a list of 1-D arrays of input values that together cover
    the whole input space; ``load(sim, values)`` writes one batch into a
    `BitPhaseSimulator`. The reference results are computed once and kept
    (about ``n_qubits`` bits per input). Returns ``check(ops) -> (ok, failing)``
    where ``failing`` is the array of input values on which the qubit bits or
    the phase differ (empty when ``ok``, and also when the trial leaves the
    bit-and-phase model, in which case ``ok`` is False).
    """
    from ..backends.bitphase import BitPhaseModelError, BitPhaseSimulator

    def run(prog, values, k):
        sim = BitPhaseSimulator(n_qubits, n_cbits, shots=len(values), seed=seed + k)
        load(sim, values)
        sim._execute(prog)
        return sim.qubits, sim.phase_turns

    probe = BitPhaseSimulator(n_qubits, n_cbits, shots=1)
    ref_prog = probe.compile(_ops_of(reference))
    refs = [run(ref_prog, np.asarray(v), k) for k, v in enumerate(batches)]

    def check(ops):
        try:
            prog = probe.compile(ops)
        except BitPhaseModelError:
            return False, np.zeros(0, dtype=np.asarray(batches[0]).dtype)
        failing = []
        for k, v in enumerate(batches):
            v = np.asarray(v)
            bits, phase = run(prog, v, k)
            ref_bits, ref_phase = refs[k]
            bad = (bits != ref_bits).any(axis=0)
            bad |= np.abs((phase - ref_phase + 0.5) % 1.0 - 0.5) > phase_tol
            if bad.any():
                failing.append(v[bad])
        if not failing:
            return True, np.zeros(0, dtype=np.asarray(batches[0]).dtype)
        return False, np.concatenate(failing)

    return check


def reduce_with_counterexamples(circuit, n_qubits: int, n_cbits: int,
                                load: Callable[[object, np.ndarray], None],
                                screening_values, exhaustive: Callable,
                                kinds: Sequence[str] = _TOFFOLI_LIKE,
                                candidates: Optional[Sequence[int]] = None,
                                seeds: Iterable[int] = (0, 1), phase_tol: float = 1e-12,
                                max_rounds: int = 8, add_per_round: int = 1024,
                                on_round: Optional[Callable[..., None]] = None):
    """Delete ops on a sample of inputs and confirm on all of them.

    Each round runs `greedy_delete` with an `equivalence_check` on the current
    sample (``screening_values``), then calls ``exhaustive(ops)`` (from
    `exhaustive_equivalence`) on the result. If it fails, up to
    ``add_per_round`` of the inputs it names join the sample and the round
    repeats from the original circuit. Returns ``(circuit, accepted, rounds)``
    for the first reduction that passes ``exhaustive``; raises `RuntimeError`
    if none does within ``max_rounds``. ``on_round(round, sample_size,
    n_accepted, ok, n_failing)`` reports progress.
    """
    values = np.unique(np.asarray(screening_values))
    rng = np.random.default_rng(0)
    for rnd in range(max_rounds):
        check = equivalence_check(circuit, n_qubits, n_cbits,
                                  lambda sim, v=values: load(sim, v), len(values),
                                  seeds=seeds, phase_tol=phase_tol)
        reduced, accepted, _ = greedy_delete(circuit, check, candidates=candidates, kinds=kinds)
        ok, failing = exhaustive(_ops_of(reduced))
        if on_round is not None:
            on_round(rnd, len(values), len(accepted), ok, len(failing))
        if ok:
            return reduced, accepted, rnd + 1
        failing = np.unique(failing)
        if len(failing) > add_per_round:
            failing = rng.choice(failing, add_per_round, replace=False)
        values = np.unique(np.concatenate([values, failing]))
    raise RuntimeError(f"no reduction passed the exhaustive check in {max_rounds} rounds")


# ── export ──────────────────────────────────────────────────────────────

def _statement(op: Dict) -> str:
    kind = op.get('type', 'gate')
    if kind == 'gate':
        args = ", ".join(f"q[{q}]" for q in op['qubits'])
        if op['params']:
            return f"{op['name']}({', '.join(repr(float(p)) for p in op['params'])}) {args};"
        return f"{op['name']} {args};"
    if kind == 'measure':
        return (f"b[{op['cbit']}] = measure q[{op['qubit']}];" if op.get('cbit') is not None
                else f"measure q[{op['qubit']}];")
    if kind == 'reset':
        return f"reset q[{op['qubit']}];"
    if kind == 'gphase':
        return f"gphase({repr(float(op['params'][0]))});"
    if kind == 'cassign':
        t = op['target']
        if op['op'] == 'not':
            return f"b[{t}] = !b[{op['source']}];"
        if op['op'] == 'copy':
            return f"b[{t}] = b[{op['source']}];"
        return f"b[{t}] = {int(op['value'])};"
    raise ValueError(f"cannot export op type '{kind}'")


def circuit_to_qasm3(circuit, n_qubits: Optional[int] = None, n_cbits: Optional[int] = None) -> str:
    """OpenQASM 3 text of a circuit (a `QASMCircuit`, or a list of ops with
    ``n_qubits`` given). ``QASMParser(extended=True).parse`` reads it back to
    the same ops; each conditioned op becomes ``if (b[k]) ...`` (``!b[k]`` for
    a required 0), nested for several conditions."""
    ops = _ops_of(circuit)
    if isinstance(circuit, QASMCircuit):
        n_qubits, n_cbits = circuit.n_qubits, circuit.n_cbits
    if n_qubits is None:
        n_qubits = 1 + max((q for o in ops for q in _qubits_of(o)), default=0)
    if n_cbits is None:
        n_cbits = 0
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n_qubits}] q;"]
    if n_cbits:
        lines.append(f"bit[{n_cbits}] b;")
    for op in ops:
        prefix = "".join(f"if ({'' if v else '!'}b[{c}]) " for c, v in (op.get('cond') or ()))
        lines.append(prefix + _statement(op))
    return "\n".join(lines) + "\n"
