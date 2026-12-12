"""Bit-and-phase simulator.

Runs reversible circuits with measurement-based uncomputation -- X, CX, CCX,
SWAP, CSWAP, diagonal phase gates, `measure`, `reset`, classical bits and
`if` -- on thousands of inputs at once, with no state vector.

Model
-----
Every qubit holds a definite classical bit and the whole register carries one
global phase. That is exact for any circuit built from permutations of the
basis states (X, CX, CCX, SWAP, CSWAP), diagonal gates (Z, S, T, P, RZ, CZ,
CP, CCZ, `gphase`) and measurements in the Z basis: none of them creates a
superposition, so the state stays one basis state times a phase. The memory is
``n_qubits * shots`` bits instead of ``2**n_qubits`` amplitudes, so a
36-qubit circuit (a state vector would need about 1 TB) runs on a laptop.

Hadamards are accepted only in the two patterns that stay inside the model,
and the circuit is rewritten before it runs:

* ``h q; measure q -> c; reset q`` -- an X-basis demolition measurement
  ("HMR"). The outcome is random (the generator is seeded) and the global
  phase is multiplied by ``(-1)**(bit * outcome)``: the phase kickback that
  the circuit corrects later with ``z`` / ``cz`` conditioned on the outcome.
* ``h t; x | cx | ccx (..., t); h t`` -- H X H = Z, a (multi-)controlled
  phase flip on the target's current bit.

Any other ``h`` (it would leave the qubit in a superposition that later gates
can entangle), any gate that is not listed above, and any gate with more
control structure than the model supports raises `BitPhaseModelError`
before the first gate runs. Nothing is approximated.

The phase is kept exactly where it matters: half-turn contributions (Z, CZ,
CCZ, `gphase(pi)`, the kickback of HMR) only flip a parity bit, so there is
no rounding however many of them accumulate; every other angle is summed
into a float64 that is reduced modulo one turn after each addition.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..circuits.parser import QASMCircuit

__all__ = ["BitPhaseSimulator", "BitPhaseModelError"]


class BitPhaseModelError(NotImplementedError):
    """The circuit leaves the bit-and-phase model (it would create a
    superposition or an entanglement the simulator does not track)."""


# phase of the |1> state, in turns, for the fixed single-qubit diagonal gates
_FIXED_TURNS = {'z': 0.5, 's': 0.25, 'sdg': -0.25, 't': 0.125, 'tdg': -0.125}
_TWO_PI = 2.0 * np.pi

# micro-op codes
_X, _CX, _CCX, _SWAP, _CSWAP, _PH, _RZ, _GPH, _MEAS, _RESET, _HMR, _CASSIGN = range(12)


class BitPhaseSimulator:
    """Simulate ``shots`` independent runs of a circuit in lock step.

    Parameters
    ----------
    n_qubits, n_cbits : register sizes (``n_cbits`` may be 0)
    shots             : number of independent runs (inputs) simulated together
    seed              : seed of the generator that draws the random outcomes of
                        X-basis measurements
    count_toffoli     : count the Toffoli-like gates that actually run (a CCX,
                        a CSWAP, a CCZ or an ``h; ccx; h`` triple counts once
                        per shot where its condition holds), in
                        ``toffoli_executed``

    Attributes
    ----------
    qubits : bool array ``(n_qubits, shots)`` -- the bit of every qubit
    cbits  : bool array ``(n_cbits, shots)`` -- the classical bits
    phase_turns : float array ``(shots,)`` -- global phase in [0, 1) turns
    toffoli_executed : total executed Toffoli-like gates over all shots (only
                       with ``count_toffoli=True``); ``toffoli_per_shot`` is the
                       average per shot
    """

    def __init__(self, n_qubits: int, n_cbits: int = 0, shots: int = 1,
                 seed: Optional[int] = None, count_toffoli: bool = False):
        if n_qubits <= 0 or shots <= 0 or n_cbits < 0:
            raise ValueError("n_qubits and shots must be positive, n_cbits >= 0")
        self.n_qubits, self.n_cbits, self.shots = n_qubits, n_cbits, shots
        self.count_toffoli = count_toffoli
        self.toffoli_executed = 0
        self._rng = np.random.default_rng(seed)
        self.reset_state()

    # ── state ────────────────────────────────────────────────────────
    def reset_state(self) -> None:
        """All qubits and classical bits 0, phase 0 (keeps the generator)."""
        self.qubits = np.zeros((self.n_qubits, self.shots), dtype=bool)
        self.cbits = np.zeros((self.n_cbits, self.shots), dtype=bool)
        self._half = np.zeros(self.shots, dtype=bool)        # parity of half turns
        self._frac = np.zeros(self.shots, dtype=np.float64)  # other phase, in [0, 1)
        self.toffoli_executed = 0

    @property
    def toffoli_per_shot(self) -> float:
        """Average executed Toffoli-like gates per shot (``count_toffoli=True``)."""
        return self.toffoli_executed / self.shots

    @property
    def phase_turns(self) -> np.ndarray:
        """Global phase of every shot, in turns, in [0, 1)."""
        return np.mod(0.5 * self._half + self._frac, 1.0)

    def write_register(self, qubits: Sequence[int], values) -> None:
        """Write integers into a register, little-endian: ``qubits[i]`` holds bit i."""
        values = np.asarray(values, dtype=np.uint64)
        if values.shape != (self.shots,):
            raise ValueError(f"expected {self.shots} values, got shape {values.shape}")
        for i, q in enumerate(qubits):
            self.qubits[q] = ((values >> np.uint64(i)) & np.uint64(1)).astype(bool)

    def read_register(self, qubits: Sequence[int]) -> np.ndarray:
        """Read a little-endian register as unsigned integers, one per shot."""
        out = np.zeros(self.shots, dtype=np.uint64)
        for i, q in enumerate(qubits):
            out |= self.qubits[q].astype(np.uint64) << np.uint64(i)
        return out

    # ── compilation ──────────────────────────────────────────────────
    def compile(self, circuit) -> List[Tuple]:
        """Lower a circuit (a `QASMCircuit` or a list of its op dicts) to the
        micro-ops that `run` executes, or raise `BitPhaseModelError`."""
        ops = circuit.ops if isinstance(circuit, QASMCircuit) else list(circuit)
        prog: List[Tuple] = []
        i, n = 0, len(ops)

        def cond_of(o):
            return tuple(o.get('cond') or ())

        def is_gate(o, *names):
            return o.get('type', 'gate') == 'gate' and (not names or o['name'] in names)

        while i < n:
            op = ops[i]
            kind = op.get('type', 'gate')
            cond = cond_of(op)
            if kind == 'measure':
                self._check_q(op['qubit'], op)
                prog.append((_MEAS, op['qubit'], op['cbit'], cond))
            elif kind == 'reset':
                self._check_q(op['qubit'], op)
                prog.append((_RESET, op['qubit'], cond))
            elif kind == 'gphase':
                prog.append((_GPH, float(op['params'][0]) / _TWO_PI, cond))
            elif kind == 'cassign':
                prog.append((_CASSIGN, op['target'], op['op'], op.get('source'),
                             op.get('value'), cond))
            elif kind == 'gate':
                step = self._compile_gate(ops, i, cond, is_gate, cond_of)
                prog.extend(step[0])
                i += step[1]
                continue
            else:
                raise BitPhaseModelError(f"op type '{kind}' is not supported")
            i += 1

        for code in prog:
            for c, _ in code[-1]:
                if not (0 <= c < self.n_cbits):
                    raise ValueError(f"classical bit {c} outside the {self.n_cbits} declared")
        for code in prog:
            if code[0] in (_MEAS, _HMR) and code[2] is not None and not (
                    0 <= code[2] < self.n_cbits):
                raise ValueError(f"classical bit {code[2]} outside the {self.n_cbits} declared")
            if code[0] == _CASSIGN:
                for c in (code[1], code[3]):
                    if c is not None and not (0 <= c < self.n_cbits):
                        raise ValueError(f"classical bit {c} outside the {self.n_cbits} declared")
        return prog

    def _check_q(self, q: int, op) -> None:
        if not (0 <= q < self.n_qubits):
            raise ValueError(f"qubit {q} outside the {self.n_qubits} declared (op {op})")

    def _compile_gate(self, ops, i, cond, is_gate, cond_of):
        op = ops[i]
        name, qs, ps = op['name'], op['qubits'], op['params']
        for q in qs:
            self._check_q(q, op)
        n = len(ops)
        if name == 'h':
            q = qs[0]
            if (i + 2 < n and ops[i + 1].get('type') == 'measure' and ops[i + 1]['qubit'] == q
                    and ops[i + 2].get('type') == 'reset' and ops[i + 2]['qubit'] == q
                    and cond_of(ops[i + 1]) == cond and cond_of(ops[i + 2]) == cond):
                return [(_HMR, q, ops[i + 1]['cbit'], cond)], 3
            if (i + 2 < n and is_gate(ops[i + 1], 'x', 'cx', 'ccx')
                    and ops[i + 1]['qubits'][-1] == q and q not in ops[i + 1]['qubits'][:-1]
                    and is_gate(ops[i + 2], 'h') and ops[i + 2]['qubits'] == [q]
                    and cond_of(ops[i + 1]) == cond and cond_of(ops[i + 2]) == cond):
                return [(_PH, tuple(ops[i + 1]['qubits']), 0.5, int(ops[i + 1]['name'] == 'ccx'), cond)], 3
            raise BitPhaseModelError(
                f"'h' on qubit {q} (op {i}) is outside the bit-and-phase model: it leaves the "
                "qubit in a superposition that later gates can entangle. Only "
                "'h; measure; reset' (X-basis measurement) and 'h; x/cx/ccx; h' (a controlled "
                "phase flip) are supported.")
        if name == 'x':
            return [(_X, qs[0], cond)], 1
        if name == 'cx':
            return [(_CX, qs[0], qs[1], cond)], 1
        if name == 'ccx':
            return [(_CCX, qs[0], qs[1], qs[2], cond)], 1
        if name == 'swap':
            return [(_SWAP, qs[0], qs[1], cond)], 1
        if name == 'cswap':
            return [(_CSWAP, qs[0], qs[1], qs[2], cond)], 1
        if name in ('i', 'id'):
            return [], 1
        if name in _FIXED_TURNS:
            return [(_PH, (qs[0],), _FIXED_TURNS[name], 0, cond)], 1
        if name in ('p', 'u1'):
            return [(_PH, (qs[0],), float(ps[0]) / _TWO_PI, 0, cond)], 1
        if name == 'rz':
            return [(_RZ, qs[0], float(ps[0]) / _TWO_PI, cond)], 1
        if name == 'cz':
            return [(_PH, tuple(qs), 0.5, 0, cond)], 1
        if name == 'ccz':
            return [(_PH, tuple(qs), 0.5, 1, cond)], 1
        if name == 'cp':
            return [(_PH, tuple(qs), float(ps[0]) / _TWO_PI, 0, cond)], 1
        raise BitPhaseModelError(
            f"gate '{name}' (op {i}) is outside the bit-and-phase model: it is neither a "
            "permutation of basis states nor a diagonal gate.")

    # ── execution ────────────────────────────────────────────────────
    def run(self, circuit) -> None:
        """Run a circuit on the current state. The whole circuit is compiled
        (and refused if it leaves the model) before any gate runs."""
        self._execute(self.compile(circuit))

    def _execute(self, prog: List[Tuple]) -> None:
        q, cb = self.qubits, self.cbits
        half, frac = self._half, self._frac
        rng, shots = self._rng, self.shots
        key, mask, ver = None, None, 0
        count = self.count_toffoli
        for code in prog:
            cond = code[-1]
            if cond:
                if key != (cond, ver):
                    m = None
                    for c, v in cond:
                        b = cb[c] if v else ~cb[c]
                        m = b if m is None else (m & b)
                    key, mask = (cond, ver), m
                m = mask
            else:
                m = None
            op = code[0]
            if op == _CX:
                d = q[code[1]] if m is None else (q[code[1]] & m)
                q[code[2]] ^= d
            elif op == _X:
                if m is None:
                    q[code[1]] ^= True
                else:
                    q[code[1]] ^= m
            elif op == _CCX:
                if count:
                    self.toffoli_executed += shots if m is None else int(m.sum())
                d = q[code[1]] & q[code[2]]
                if m is not None:
                    d &= m
                q[code[3]] ^= d
            elif op == _PH:
                qs, turns = code[1], code[2]
                if count and code[3]:
                    self.toffoli_executed += shots if m is None else int(m.sum())
                bits = q[qs[0]]
                for a in qs[1:]:
                    bits = bits & q[a]
                if m is not None:
                    bits = bits & m
                if turns == 0.5:
                    half ^= bits
                else:
                    frac += turns * bits
                    np.mod(frac, 1.0, out=frac)
            elif op == _SWAP:
                d = q[code[1]] ^ q[code[2]]
                if m is not None:
                    d &= m
                q[code[1]] ^= d
                q[code[2]] ^= d
            elif op == _CSWAP:
                if count:
                    self.toffoli_executed += shots if m is None else int(m.sum())
                d = (q[code[2]] ^ q[code[3]]) & q[code[1]]
                if m is not None:
                    d &= m
                q[code[2]] ^= d
                q[code[3]] ^= d
            elif op == _HMR:
                r = rng.integers(0, 2, shots).astype(bool)
                kick = q[code[1]] & r
                half ^= kick if m is None else (kick & m)
                if code[2] is not None:
                    if m is None:
                        cb[code[2]] = r
                    else:
                        cb[code[2]][m] = r[m]
                    ver += 1
                if m is None:
                    q[code[1]] = False
                else:
                    q[code[1]] &= ~m
            elif op == _MEAS:
                if code[2] is not None:
                    if m is None:
                        cb[code[2]] = q[code[1]]
                    else:
                        cb[code[2]][m] = q[code[1]][m]
                    ver += 1
            elif op == _RESET:
                if m is None:
                    q[code[1]] = False
                else:
                    q[code[1]] &= ~m
            elif op == _RZ:
                contrib = code[2] * (q[code[1]].astype(np.float64) - 0.5)
                if m is not None:
                    contrib = contrib * m
                frac += contrib
                np.mod(frac, 1.0, out=frac)
            elif op == _GPH:
                turns = code[1]
                if turns == 0.5:
                    half ^= (m if m is not None else True)
                else:
                    frac += turns * (m if m is not None else 1.0)
                    np.mod(frac, 1.0, out=frac)
            elif op == _CASSIGN:
                target, how, src, value = code[1], code[2], code[3], code[4]
                if how == 'not':
                    new = ~cb[src]
                elif how == 'copy':
                    new = cb[src]
                else:
                    new = np.full(shots, bool(value))
                if m is None:
                    cb[target] = new
                else:
                    cb[target][m] = new[m]
                ver += 1
            else:  # pragma: no cover - compile() only emits the codes above
                raise BitPhaseModelError(f"unknown micro-op {op}")
