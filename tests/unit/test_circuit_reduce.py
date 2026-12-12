"""
Tests for dense_evolution/circuits/reduce.py: provable cancellation of
inverse pairs, empirical deletion with a user check, the BitPhaseSimulator
equivalence check, and the OpenQASM 3 export.
"""
import numpy as np
import pytest

from dense_evolution import (BitPhaseSimulator, QASMCircuit, QASMParser, cancel_inverse_pairs,
                             circuit_to_qasm3, equivalence_check, exhaustive_equivalence,
                             gate_counts, greedy_delete, reduce_with_counterexamples,
                             toffoli_count)

H3 = 'OPENQASM 3.0; include "stdgates.inc"; '


def circuit(body, nq, nb=0):
    decl = f"qubit[{nq}] q; " + (f"bit[{nb}] b; " if nb else "")
    return QASMParser(extended=True).parse(H3 + decl + body)


def names(circ):
    return [o['name'] if o.get('type', 'gate') == 'gate' else o['type'] for o in circ.ops]


class TestCancelInversePairs:
    @pytest.mark.parametrize("body", [
        "x q[0]; x q[0];", "cx q[0], q[1]; cx q[0], q[1];", "z q[1]; z q[1];", "h q[0]; h q[0];",
        "ccx q[0], q[1], q[2]; ccx q[1], q[0], q[2];",          # controls swapped
        "cz q[0], q[1]; cz q[1], q[0];", "swap q[0], q[1]; swap q[1], q[0];",
        "cswap q[0], q[1], q[2]; cswap q[0], q[2], q[1];",      # targets swapped
    ])
    def test_adjacent_identical_pair_cancels(self, body):
        out, n = cancel_inverse_pairs(circuit(body, 3))
        assert n == 2 and out.ops == []

    def test_nested_pairs_cancel_in_one_call(self):
        out, n = cancel_inverse_pairs(circuit("x q[0]; cx q[0], q[1]; cx q[0], q[1]; x q[0];", 2))
        assert n == 4 and out.ops == []

    def test_an_unrelated_op_in_between_does_not_block(self):
        out, n = cancel_inverse_pairs(circuit("x q[0]; cx q[1], q[2]; x q[0];", 3))
        assert n == 2 and names(out) == ['cx']

    @pytest.mark.parametrize("body", [
        "cx q[0], q[1]; z q[0]; cx q[0], q[1];",                 # touches the control
        "cx q[0], q[1]; x q[1]; cx q[0], q[1];",                 # touches the target
        "x q[0]; h q[0]; x q[0];",
        "x q[0]; b[0] = measure q[0]; x q[0];",
        "x q[0]; reset q[0]; x q[0];",
        "cx q[0], q[1]; cx q[1], q[0];",                         # not the same gate
        "cx q[0], q[1]; cx q[1], q[0]; cx q[0], q[1];",
        "x q[0]; z q[0];",
    ])
    def test_blockers_and_different_gates_stay(self, body):
        circ = circuit(body, 2, nb=1)
        out, n = cancel_inverse_pairs(circ)
        assert n == 0 and out.ops == circ.ops

    def test_same_condition_cancels_different_condition_does_not(self):
        out, n = cancel_inverse_pairs(circuit("if (b[0]) x q[1]; if (b[0]) x q[1];", 2, nb=1))
        assert n == 2
        for body in ("if (b[0]) x q[1]; if (!b[0]) x q[1];", "if (b[0]) x q[1]; x q[1];"):
            assert cancel_inverse_pairs(circuit(body, 2, nb=1))[1] == 0

    def test_a_write_to_the_condition_bit_in_between_blocks_the_pair(self):
        body = "if (b[0]) x q[1]; b[0] = !b[0]; if (b[0]) x q[1];"
        assert cancel_inverse_pairs(circuit(body, 2, nb=1))[1] == 0
        body = "if (b[0]) x q[1]; b[1] = !b[1]; if (b[0]) x q[1];"     # another bit: fine
        assert cancel_inverse_pairs(circuit(body, 2, nb=2))[1] == 2

    def test_accepts_and_returns_a_plain_op_list(self):
        circ = circuit("x q[0]; x q[0]; h q[1]; h q[1]; z q[0];", 2)
        out, n = cancel_inverse_pairs(circ.ops)
        assert isinstance(out, list) and n == 4 and [o['name'] for o in out] == ['z']

    def test_result_is_equivalent_on_random_circuits(self):
        rng = np.random.default_rng(0)
        gates = ["x q[{a}];", "cx q[{a}], q[{b}];", "ccx q[{a}], q[{b}], q[{c}];",
                 "swap q[{a}], q[{b}];", "z q[{a}];", "cz q[{a}], q[{b}];",
                 "cswap q[{a}], q[{b}], q[{c}];", "p(0.3) q[{a}];"]
        for _ in range(12):
            lines = []
            for _ in range(30):
                a, b, c = rng.permutation(4)[:3]
                line = gates[rng.integers(len(gates))].format(a=a, b=b, c=c)
                lines += [line] * (2 if rng.random() < 0.5 else 1)     # many adjacent duplicates
            circ = circuit(" ".join(lines), 4)
            out, removed = cancel_inverse_pairs(circ)
            assert removed > 0 and removed % 2 == 0
            results = []
            for c in (circ, out):
                sim = BitPhaseSimulator(4, shots=16)
                sim.write_register(range(4), np.arange(16))
                sim.run(c)
                results.append((sim.qubits.copy(), sim.phase_turns.copy()))
            assert np.array_equal(results[0][0], results[1][0])
            assert np.allclose((results[0][1] - results[1][1] + 0.5) % 1 - 0.5, 0, atol=1e-12)


class TestCounts:
    def test_gate_counts_and_toffoli_count(self):
        circ = circuit("x q[0]; ccx q[0], q[1], q[2]; cswap q[0], q[1], q[2]; "
                       "b[0] = measure q[2]; reset q[2]; if (b[0]) ccx q[0], q[1], q[2];", 3, nb=1)
        assert gate_counts(circ) == {'x': 1, 'ccx': 2, 'cswap': 1, 'measure': 1, 'reset': 1}
        assert toffoli_count(circ) == 3


# q0, q1 = inputs; q2 = AND ancilla; q3 = never set. The last ccx can never fire.
TOY = ("ccx q[0], q[1], q[2]; cx q[2], q[0]; cx q[2], q[0]; "
       "ccx q[2], q[3], q[1]; ccx q[0], q[1], q[2];")


class TestGreedyDeleteAndEquivalenceCheck:
    def setup_method(self):
        self.circ = circuit(TOY, 4)
        self.check = equivalence_check(
            self.circ, 4, 0, lambda sim: sim.write_register([0, 1], np.arange(4)), shots=4)

    def test_reference_passes_and_a_needed_gate_fails(self):
        assert self.check(self.circ.ops) is True
        assert self.check(self.circ.ops[1:]) is False          # without the first ccx

    def test_a_gate_that_can_never_fire_is_deleted_and_needed_ones_are_kept(self):
        out, accepted, trials = greedy_delete(self.circ, self.check)
        assert trials == 3 and accepted == [3]
        assert toffoli_count(out) == 2

    def test_phase_matters(self):
        circ = circuit("cz q[0], q[1]; ccx q[0], q[1], q[2]; ccx q[0], q[1], q[2];", 3)
        check = equivalence_check(circ, 3, 0, lambda s: s.write_register([0, 1], np.arange(4)), 4)
        _, accepted, _ = greedy_delete(circ, check, kinds=('cz', 'ccx'))
        assert 0 not in accepted                                # the cz changes the phase

    def test_candidates_callback_and_trial_limit(self):
        seen = []
        _, accepted, trials = greedy_delete(self.circ, self.check, candidates=[3, 0, 4],
                                            max_trials=2, on_trial=lambda i, ok: seen.append((i, ok)))
        assert trials == 2 and seen == [(3, True), (0, False)] and accepted == [3]

    def test_trial_that_leaves_the_model_fails_instead_of_raising(self):
        circ = circuit("h q[2]; ccx q[0], q[1], q[2]; h q[2];", 3)
        check = equivalence_check(circ, 3, 0, lambda s: s.write_register([0, 1], np.arange(4)), 4)
        out, accepted, _ = greedy_delete(circ, check, kinds=('ccx',))
        assert accepted == [] and len(out.ops) == 3

    def test_deletion_must_hold_for_every_seed(self):
        body = ("ccx q[0], q[1], q[2]; h q[2]; b[0] = measure q[2]; reset q[2]; "
                "if (b[0]) cz q[0], q[1];")
        circ = circuit(body, 3, nb=1)
        check = equivalence_check(circ, 3, 1, lambda s: s.write_register([0, 1], np.arange(4)), 4,
                                  seeds=range(5))
        _, accepted, _ = greedy_delete(circ, check, kinds=('cz',))
        assert accepted == []                                   # without the fix-up the phase is wrong


class TestExport:
    SRC = ("qubit[5] q; bit[6] b; x q[0]; p(0.3) q[1]; cx q[0], q[1]; ccx q[0], q[1], q[2]; "
           "cswap q[2], q[3], q[4]; h q[3]; b[0] = measure q[3]; reset q[3]; "
           "if (b[0]) cz q[0], q[1]; if (!b[0]) x q[2]; if (b[1]) { if (!b[2]) { z q[4]; } } "
           "b[3] = !b[0]; b[4] = b[3]; b[5] = 1; gphase(pi/3); measure q[4]; "
           "if (b[0]) b[1] = measure q[1];")

    def test_round_trip_gives_the_same_ops(self):
        circ = QASMParser(extended=True).parse(H3 + self.SRC)
        text = circuit_to_qasm3(circ)
        again = QASMParser(extended=True).parse(text)
        assert (again.n_qubits, again.n_cbits) == (circ.n_qubits, circ.n_cbits)
        assert again.ops == circ.ops
        assert any(o.get('cond') and len(o['cond']) == 2 for o in again.ops)

    def test_list_of_ops_needs_no_header_data(self):
        circ = circuit("x q[1]; cx q[1], q[2];", 3)
        text = circuit_to_qasm3(circ.ops)
        assert "qubit[3] q;" in text and "\nbit[" not in text
        assert QASMParser(extended=True).parse(text).ops == circ.ops

    def test_unknown_op_type_raises(self):
        with pytest.raises(ValueError, match="cannot export"):
            circuit_to_qasm3([{'type': 'teleport'}], n_qubits=1)


def test_reduction_pipeline_end_to_end():
    body = "x q[3]; x q[3]; " + TOY + " z q[0]; z q[0];"
    circ = circuit(body, 4)
    check_ref = equivalence_check(circ, 4, 0, lambda s: s.write_register([0, 1], np.arange(4)), 4)
    step1, n = cancel_inverse_pairs(circ)
    step2, accepted, _ = greedy_delete(step1, check_ref)
    assert n == 6 and len(accepted) == 1                       # x x, cx cx, z z
    assert toffoli_count(step2) == toffoli_count(circ) - 1
    assert len(step2.ops) == len(circ.ops) - 7
    assert check_ref(step2.ops) is True
    assert QASMParser(extended=True).parse(circuit_to_qasm3(step2)).ops == step2.ops


# q0..q2 = inputs (values 0..7), q3 = output. The ccx fires only for inputs 3 and 7.
RARE = "cx q[2], q[3]; ccx q[0], q[1], q[3];"


class TestExhaustiveEquivalenceAndCounterexamples:
    def setup_method(self):
        self.circ = circuit(RARE, 4)
        self.load = lambda sim, v: sim.write_register([0, 1, 2], v)
        self.exh = exhaustive_equivalence(self.circ, 4, 0, self.load, [np.arange(8)])

    def test_reference_passes_and_a_broken_trial_names_its_failing_inputs(self):
        ok, failing = self.exh(self.circ.ops)
        assert ok is True and len(failing) == 0
        ok, failing = self.exh(self.circ.ops[:1])                  # without the ccx
        assert ok is False and sorted(failing.tolist()) == [3, 7]

    def test_trial_outside_the_model_fails_with_no_inputs_named(self):
        ok, failing = self.exh(circuit("h q[0];", 4).ops)
        assert ok is False and len(failing) == 0

    def test_batches_are_all_checked(self):
        exh = exhaustive_equivalence(self.circ, 4, 0, self.load, [np.arange(4), np.arange(4, 8)])
        ok, failing = exh(self.circ.ops[:1])
        assert ok is False and sorted(failing.tolist()) == [3, 7]

    def test_a_sample_that_misses_the_inputs_accepts_a_wrong_deletion_the_loop_corrects_it(self):
        sample = [0, 1, 2, 4, 5, 6]                                # no input with q0 = q1 = 1
        check = equivalence_check(self.circ, 4, 0, lambda s: self.load(s, np.array(sample)), len(sample))
        _, accepted, _ = greedy_delete(self.circ, check, kinds=('ccx',))
        assert accepted == [1]                                     # wrong: the sample cannot see it
        seen = []
        out, accepted, rounds = reduce_with_counterexamples(
            self.circ, 4, 0, self.load, sample, self.exh, kinds=('ccx',),
            on_round=lambda *a: seen.append(a))
        assert accepted == [] and rounds == 2 and len(out.ops) == 2
        assert seen[0] == (0, 6, 1, False, 2) and seen[1][3] is True

    def test_a_needed_gate_is_kept_and_a_gate_that_never_fires_is_removed(self):
        circ = circuit("cx q[2], q[3]; ccx q[3], q[0], q[1]; x q[3]; x q[3];", 4)
        exh = exhaustive_equivalence(circ, 4, 0, self.load, [np.arange(8)])
        # q3 is 0 until the cx copies q2 into it, so the ccx fires for q2 = q0 = 1: needed
        out, accepted, rounds = reduce_with_counterexamples(
            circ, 4, 0, self.load, [0, 1], exh, kinds=('ccx',))
        assert accepted == [] and rounds >= 1
        circ = circuit("ccx q[3], q[0], q[1]; cx q[2], q[3];", 4)   # q3 is still 0 at the ccx
        exh = exhaustive_equivalence(circ, 4, 0, self.load, [np.arange(8)])
        out, accepted, rounds = reduce_with_counterexamples(
            circ, 4, 0, self.load, [0, 1], exh, kinds=('ccx',))
        assert accepted == [0] and rounds == 1

    def test_gives_up_with_an_error_after_max_rounds(self):
        with pytest.raises(RuntimeError, match="1 rounds"):
            reduce_with_counterexamples(self.circ, 4, 0, self.load, [0, 1, 2, 4], self.exh,
                                        kinds=('ccx',), max_rounds=1)
