"""
Tests for BitPhaseSimulator (dense_evolution/backends/bitphase.py): reversible
circuits with measurement-based uncomputation, simulated as one classical bit
per qubit plus a global phase.

Phases are cross-checked against the state-vector simulator on circuits made
of permutations and diagonal gates, where both must agree; the X-basis
measurement ("HMR") and the controlled phase flip written as H X H are
checked against their closed-form behaviour.
"""
import math

import numpy as np
import pytest

from dense_evolution import (BitPhaseModelError, BitPhaseSimulator, DenseSVSimulator,
                             QASMParser)

H3 = 'OPENQASM 3.0; include "stdgates.inc"; '


def circuit(body, nq, nb=0):
    decl = f"qubit[{nq}] q; " + (f"bit[{nb}] b; " if nb else "")
    return QASMParser(extended=True).parse(H3 + decl + body)


def run_all_inputs(body, nq, nb=0, qubits=None, seed=0):
    """One shot per value of `qubits` (default: all of them); returns the simulator."""
    qubits = list(range(nq)) if qubits is None else list(qubits)
    circ = circuit(body, nq, nb)
    sim = BitPhaseSimulator(nq, nb, shots=2 ** len(qubits), seed=seed)
    sim.write_register(qubits, np.arange(2 ** len(qubits)))
    sim.run(circ)
    return sim


class TestRegisters:
    def test_write_read_round_trip_is_little_endian(self):
        sim = BitPhaseSimulator(6, shots=4)
        sim.write_register([0, 1, 2, 3], [1, 2, 5, 15])
        assert sim.read_register([0, 1, 2, 3]).tolist() == [1, 2, 5, 15]
        assert sim.qubits[1].tolist() == [False, True, False, True]   # bit 1 of 1, 2, 5, 15

    def test_wrong_number_of_values_raises(self):
        with pytest.raises(ValueError):
            BitPhaseSimulator(2, shots=3).write_register([0], [1, 2])

    def test_bad_sizes_raise(self):
        for args in ((0, 0, 1), (2, 0, 0), (2, -1, 1)):
            with pytest.raises(ValueError):
                BitPhaseSimulator(*args)


class TestPermutationGates:
    def test_x_cx_ccx_truth_tables(self):
        sim = run_all_inputs("x q[0]; cx q[0], q[1]; ccx q[0], q[1], q[2];", 3)
        for v in range(8):
            a, b, c = v & 1, (v >> 1) & 1, (v >> 2) & 1
            a ^= 1
            b ^= a
            c ^= a & b
            assert sim.read_register([0, 1, 2])[v] == a | (b << 1) | (c << 2)
        assert np.all(sim.phase_turns == 0.0)

    def test_swap_and_cswap(self):
        sim = run_all_inputs("swap q[0], q[1]; cswap q[2], q[0], q[3];", 4)
        for v in range(16):
            a, b, c, d = [(v >> i) & 1 for i in range(4)]
            a, b = b, a
            if c:
                a, d = d, a
            assert sim.read_register([0, 1, 2, 3])[v] == a | (b << 1) | (c << 2) | (d << 3)

    def test_identity_gates_do_nothing(self):
        sim = run_all_inputs("id q[0]; x q[1];", 2)
        assert sim.read_register([0, 1]).tolist() == [2, 3, 0, 1]


GATES_FOR_CROSS_CHECK = [
    "x q[{a}];", "cx q[{a}], q[{b}];", "ccx q[{a}], q[{b}], q[{c}];", "swap q[{a}], q[{b}];",
    "z q[{a}];", "s q[{a}];", "sdg q[{a}];", "t q[{a}];", "tdg q[{a}];",
    "p(0.3) q[{a}];", "rz(0.7) q[{a}];", "cz q[{a}], q[{b}];", "cp(1.1) q[{a}], q[{b}];",
]


@pytest.mark.parametrize("seed", range(6))
def test_phase_and_bits_match_the_state_vector_simulator(seed):
    rng = np.random.default_rng(seed)
    n = 3
    lines = []
    for _ in range(14):
        a, b, c = rng.permutation(n)
        lines.append(GATES_FOR_CROSS_CHECK[rng.integers(len(GATES_FOR_CROSS_CHECK))].format(a=a, b=b, c=c))
    body = " ".join(lines)

    ours = run_all_inputs(body, n)
    for v in range(2 ** n):
        prep = " ".join(f"x q[{i}];" for i in range(n) if (v >> i) & 1)
        full = QASMParser().parse(f"qreg q[{n}]; {prep} {body}")
        ref = DenseSVSimulator(n_qubits=n, use_float32=False)
        ref.run_circuit(full.to_tuples())
        sv = np.asarray(ref.get_statevector())
        idx = int(np.argmax(np.abs(sv)))
        assert abs(sv[idx]) == pytest.approx(1.0, abs=1e-9)
        out = sum(((idx >> (n - 1 - i)) & 1) << i for i in range(n))     # qubit 0 is the MSB
        assert int(ours.read_register(range(n))[v]) == out
        ref_turns = (np.angle(sv[idx]) / (2 * math.pi)) % 1.0
        diff = (ours.phase_turns[v] - ref_turns + 0.5) % 1.0 - 0.5
        assert abs(diff) < 1e-9


class TestClassicalControl:
    def test_measure_copies_the_bit_and_conditions_skip_when_false(self):
        sim = run_all_inputs("b[0] = measure q[0]; if (b[0]) x q[1];", 2, nb=1, qubits=[0])
        assert sim.read_register([0, 1]).tolist() == [0, 3]
        assert sim.cbits[0].tolist() == [False, True]

    def test_cassign_not_copy_set_and_nested_conditions(self):
        body = ("b[0] = measure q[0]; b[1] = !b[0]; b[2] = b[1]; b[3] = 1; "
                "if (b[1]) { x q[1]; if (b[2]) { x q[2]; } } if (!b[3]) x q[3];")
        sim = run_all_inputs(body, 4, nb=4, qubits=[0])
        assert sim.read_register([0, 1, 2, 3]).tolist() == [0b0110, 0b0001]
        assert sim.cbits[:, 0].tolist() == [False, True, True, True]
        assert sim.cbits[:, 1].tolist() == [True, False, False, True]

    def test_condition_is_tested_per_shot_with_its_own_value(self):
        sim = run_all_inputs("b[0] = measure q[0]; b[1] = measure q[1]; "
                             "if (b[0] == 1) x q[2]; if (b[1] == 0) x q[3];", 4, nb=2, qubits=[0, 1])
        for v in range(4):
            a, b = v & 1, (v >> 1) & 1
            assert sim.read_register([2, 3])[v] == (a | ((1 - b) << 1))

    def test_reset_and_conditional_reset(self):
        sim = run_all_inputs("b[0] = measure q[0]; reset q[1]; if (b[0]) reset q[2];", 3, nb=1)
        for v in range(8):
            a, c = v & 1, (v >> 2) & 1
            assert sim.read_register([0, 1, 2])[v] == a | (0 if a else (c << 2))

    def test_gphase_half_and_other_angles(self):
        sim = run_all_inputs("b[0] = measure q[0]; if (b[0]) gphase(pi); gphase(pi/2);", 1, nb=1)
        assert sim.phase_turns.tolist() == pytest.approx([0.25, 0.75])

    def test_conditional_measure_leaves_the_bit_untouched_when_skipped(self):
        sim = run_all_inputs("b[1] = 1; if (b[0]) { b[1] = measure q[1]; }", 2, nb=2, qubits=[1])
        assert sim.cbits[1].tolist() == [True, True]   # b[0] is 0: the measurement is skipped


class TestPhaseKickbackPatterns:
    def test_hmr_uncomputation_with_the_fixup_leaves_zero_phase_for_every_outcome(self):
        # q2 = q0 AND q1, uncomputed by an X-basis measurement and a conditional CZ
        body = ("ccx q[0], q[1], q[2]; h q[2]; b[0] = measure q[2]; reset q[2]; "
                "if (b[0]) cz q[0], q[1];")
        for seed in range(8):
            sim = run_all_inputs(body, 3, nb=1, qubits=[0, 1], seed=seed)
            assert sim.read_register([0, 1, 2]).tolist() == [0, 1, 2, 3]
            assert np.all(sim.phase_turns == 0.0)

    def test_hmr_without_the_fixup_leaves_the_kickback(self):
        body = "ccx q[0], q[1], q[2]; h q[2]; b[0] = measure q[2]; reset q[2];"
        sim = run_all_inputs(body, 3, nb=1, qubits=[0, 1], seed=3)
        both = np.array([False, False, False, True])
        expected = 0.5 * (both & sim.cbits[0])
        assert sim.phase_turns.tolist() == expected.tolist()
        # the random outcomes are really random: both values occur
        wide = BitPhaseSimulator(3, 1, shots=2000, seed=1)
        wide.qubits[2] = True
        wide.run(circuit("h q[2]; b[0] = measure q[2]; reset q[2];", 3, 1))
        assert 0.4 < wide.cbits[0].mean() < 0.6
        assert not wide.qubits.any()

    def test_conditional_hmr_skips_outcome_and_phase_when_false(self):
        body = "if (b[0]) { h q[1]; b[1] = measure q[1]; reset q[1]; }"
        sim = BitPhaseSimulator(2, 2, shots=4, seed=0)
        sim.qubits[1] = True
        sim.cbits[0] = [False, True, False, True]
        sim.run(circuit(body, 2, 2))
        assert sim.cbits[1][[0, 2]].tolist() == [False, False]     # skipped
        assert sim.qubits[1].tolist() == [True, False, True, False]

    @pytest.mark.parametrize("gate, qubits, bits_needed", [
        ("x", [2], 1), ("cx", [0, 2], 2), ("ccx", [0, 1, 2], 3)])
    def test_h_x_h_is_a_controlled_phase_flip(self, gate, qubits, bits_needed):
        args = ", ".join(f"q[{i}]" for i in qubits)
        sim = run_all_inputs(f"h q[2]; {gate} {args}; h q[2];", 3)
        for v in range(8):
            bits = [(v >> i) & 1 for i in range(3)]
            want = 0.5 if all(bits[i] for i in qubits) else 0.0
            assert sim.phase_turns[v] == want
        assert sim.read_register([0, 1, 2]).tolist() == list(range(8))

    def test_conditional_h_x_h(self):
        body = "b[0] = measure q[0]; if (b[0]) { h q[1]; cx q[0], q[1]; h q[1]; }"
        sim = run_all_inputs(body, 2, nb=1)
        assert sim.phase_turns.tolist() == [0.0, 0.0, 0.0, 0.5]


class TestOutsideTheModelIsRefusedBeforeAnythingRuns:
    @pytest.mark.parametrize("body, fragment", [
        ("h q[0]; cx q[0], q[1];", "superposition"),
        ("h q[0]; b[0] = measure q[0];", "superposition"),               # no reset
        ("h q[0]; reset q[0];", "superposition"),
        ("h q[0]; cx q[1], q[0]; x q[1]; h q[0];", "superposition"),     # not a single x/cx/ccx
        ("h q[1]; cx q[1], q[0]; h q[1];", "superposition"),             # h qubit is the control
        ("rx(0.5) q[0];", "outside the bit-and-phase model"),
        ("ry(0.5) q[0];", "outside the bit-and-phase model"),
        ("cy q[0], q[1];", "outside the bit-and-phase model"),
    ])
    def test_refusal(self, body, fragment):
        circ = circuit("x q[1]; " + body, 2, 1)
        sim = BitPhaseSimulator(2, 1, shots=2)
        with pytest.raises(BitPhaseModelError, match=fragment):
            sim.run(circ)
        assert not sim.qubits.any(), "the circuit ran partly before it was refused"

    def test_mismatching_conditions_inside_a_pattern_are_refused(self):
        circ = circuit("if (b[0]) h q[1]; cx q[0], q[1]; h q[1];", 2, 1)
        with pytest.raises(BitPhaseModelError):
            BitPhaseSimulator(2, 1).run(circ)

    def test_error_is_a_notimplementederror(self):
        assert issubclass(BitPhaseModelError, NotImplementedError)

    def test_out_of_range_indices_raise(self):
        circ = circuit("x q[1]; b[0] = measure q[1];", 2, 1)
        with pytest.raises(ValueError, match="qubit"):
            BitPhaseSimulator(1, 1).run(circ)
        with pytest.raises(ValueError, match="classical bit"):
            BitPhaseSimulator(2, 0).run(circ)


class TestPhaseAccuracy:
    def test_half_turns_are_exact_however_many_accumulate(self):
        sim = BitPhaseSimulator(1, shots=1)
        sim.qubits[0] = True
        sim.run(circuit("p(1e-9) q[0]; " + "z q[0]; " * 10001, 1))
        assert sim.phase_turns[0] == pytest.approx(0.5 + 1e-9 / (2 * math.pi), abs=1e-16)

    def test_many_small_rotations_keep_full_double_precision(self):
        sim = BitPhaseSimulator(1, shots=1)
        sim.qubits[0] = True
        n = 2000
        sim.run(circuit("p(1e-10) q[0]; " * n + "z q[0]; " * 4001, 1))
        want = (n * 1e-10 / (2 * math.pi) + 0.5) % 1.0
        assert abs(sim.phase_turns[0] - want) < 1e-15

    def test_phase_is_reduced_to_a_turn(self):
        sim = BitPhaseSimulator(1, shots=2)
        sim.qubits[0] = [True, False]
        sim.run(circuit("p(7*pi/4) q[0]; p(7*pi/4) q[0];", 1))
        assert sim.phase_turns.tolist() == pytest.approx([0.75, 0.0])


class TestApiDetails:
    def test_seed_makes_the_random_outcomes_reproducible(self):
        circ = circuit("h q[0]; b[0] = measure q[0]; reset q[0];", 1, 1)
        outs = []
        for seed in (5, 5, 6):
            sim = BitPhaseSimulator(1, 1, shots=64, seed=seed)
            sim.run(circ)
            outs.append(sim.cbits[0].copy())
        assert np.array_equal(outs[0], outs[1]) and not np.array_equal(outs[0], outs[2])

    def test_runs_a_plain_unitary_qasmcircuit_from_the_default_parser(self):
        circ = QASMParser().parse("qreg q[2]; x q[0]; cx q[0], q[1]; z q[1];")
        sim = BitPhaseSimulator(2, shots=1)
        sim.run(circ)
        assert sim.read_register([0, 1]).tolist() == [3] and sim.phase_turns[0] == 0.5

    def test_reset_state_clears_everything(self):
        sim = run_all_inputs("x q[0]; z q[0]; b[0] = measure q[0];", 1, nb=1)
        sim.reset_state()
        assert not sim.qubits.any() and not sim.cbits.any() and not sim.phase_turns.any()

    def test_compile_returns_micro_ops_and_run_accepts_a_list_of_ops(self):
        circ = circuit("x q[0]; cx q[0], q[1];", 2)
        sim = BitPhaseSimulator(2, shots=1)
        assert len(sim.compile(circ)) == 2
        sim.run(circ.ops)
        assert sim.read_register([0, 1]).tolist() == [3]


class TestToffoliCounter:
    def count(self, body, nq, nb=0, shots=4, qubits=None):
        sim = BitPhaseSimulator(nq, nb, shots=shots, count_toffoli=True)
        if qubits is not None:
            sim.write_register(qubits, np.arange(shots))
        sim.run(circuit(body, nq, nb))
        return sim

    def test_unconditional_gates_count_once_per_shot(self):
        sim = self.count("ccx q[0], q[1], q[2]; cswap q[0], q[1], q[2]; cx q[0], q[1]; x q[0];", 3)
        assert sim.toffoli_executed == 8 and sim.toffoli_per_shot == 2.0

    def test_conditioned_gates_count_only_where_the_condition_holds(self):
        sim = self.count("b[0] = measure q[0]; if (b[0]) ccx q[0], q[1], q[2];", 3, nb=1, qubits=[0, 1])
        assert sim.toffoli_executed == 2                       # shots 1 and 3 have q0 = 1

    def test_h_ccx_h_counts_once_and_h_cx_h_not_at_all(self):
        assert self.count("h q[2]; ccx q[0], q[1], q[2]; h q[2];", 3).toffoli_executed == 4
        assert self.count("h q[1]; cx q[0], q[1]; h q[1];", 2).toffoli_executed == 0

    def test_counter_is_off_by_default_and_resets_with_the_state(self):
        sim = BitPhaseSimulator(3, shots=4)
        sim.run(circuit("ccx q[0], q[1], q[2];", 3))
        assert sim.toffoli_executed == 0
        sim = self.count("ccx q[0], q[1], q[2];", 3)
        assert sim.toffoli_executed == 4
        sim.reset_state()
        assert sim.toffoli_executed == 0
