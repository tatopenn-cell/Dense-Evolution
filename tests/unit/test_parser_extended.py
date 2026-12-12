"""
Extended-mode tests for QASMParser: measure, reset, gphase, classical
assignment and classical control become ops of the intermediate
representation instead of being dropped or refused.

The patterns are the ones of a 36-qubit circuit built from reversible logic
with measurement-based uncomputation: `h q; b = measure q; reset q;` followed
by `if (b) cz ...`, nested conditions and bit inversions.
"""
import math

import pytest

from dense_evolution import QASMParser
from dense_evolution.circuits import QASMCircuit, QASMUnsupportedError

H2 = 'OPENQASM 2.0; include "qelib1.inc"; '
H3 = 'OPENQASM 3.0; include "stdgates.inc"; '


def parse(src):
    return QASMParser(extended=True).parse(src)


class TestMeasureResetGphase:
    def test_hmr_pattern_and_conditional_fixup(self):
        circ = parse(H3 + "qubit[4] q; bit[3] b; x q[2]; h q[2]; b[0] = measure q[2]; "
                          "reset q[2]; if (b[0]) cz q[0], q[1];")
        assert [o['type'] for o in circ.ops] == ['gate', 'gate', 'measure', 'reset', 'gate']
        assert circ.ops[2] == {'type': 'measure', 'qubit': 2, 'cbit': 0}
        assert circ.ops[3] == {'type': 'reset', 'qubit': 2}
        assert circ.ops[4]['name'] == 'cz' and circ.ops[4]['cond'] == [(0, 1)]
        assert 'cond' not in circ.ops[0]

    def test_qasm2_measure_arrow_into_a_single_bit(self):
        circ = parse(H2 + "qreg q[2]; creg c[2]; h q[0]; measure q[0] -> c[1];")
        assert circ.ops[1] == {'type': 'measure', 'qubit': 0, 'cbit': 1}

    def test_register_measure_broadcasts_qubit_to_bit(self):
        circ = parse(H2 + "qreg q[2]; creg c[2]; measure q -> c;")
        assert circ.ops == [{'type': 'measure', 'qubit': 0, 'cbit': 0},
                            {'type': 'measure', 'qubit': 1, 'cbit': 1}]

    def test_measure_without_target_discards_the_result(self):
        circ = parse(H3 + "qubit[2] q; measure q[1];")
        assert circ.ops == [{'type': 'measure', 'qubit': 1, 'cbit': None}]

    def test_register_size_mismatch_raises(self):
        with pytest.raises(QASMUnsupportedError, match="2 qubits into 3"):
            parse(H3 + "qubit[2] q; bit[3] b; measure q -> b;")

    def test_gate_after_measure_is_allowed_in_extended_mode(self):
        circ = parse(H2 + "qreg q[1]; creg c[1]; h q[0]; measure q[0] -> c[0]; x q[0];")
        assert [o['type'] for o in circ.ops] == ['gate', 'measure', 'gate']

    def test_reset_single_qubit_and_register(self):
        circ = parse(H3 + "qubit[3] q; reset q[1]; reset q;")
        assert [o['qubit'] for o in circ.ops] == [1, 0, 1, 2]
        assert all(o['type'] == 'reset' for o in circ.ops)

    def test_gphase_evaluates_the_angle(self):
        circ = parse(H3 + "qubit[1] q; gphase(pi/2);")
        assert circ.ops[0]['type'] == 'gphase'
        assert circ.ops[0]['params'] == pytest.approx([math.pi / 2])

    def test_36_qubit_declarations_keep_the_counts(self):
        circ = parse(H3 + "qubit[36] q; bit[2142] b; x q[22]; h q[5]; "
                          "b[2141] = measure q[5]; reset q[5];")
        assert circ.n_qubits == 36 and circ.n_cbits == 2142
        assert circ.ops[2] == {'type': 'measure', 'qubit': 5, 'cbit': 2141}


class TestClassicalAssignment:
    def test_not_copy_set_and_conditional_not(self):
        circ = parse(H3 + "qubit[1] q; bit[3] b; b[1] = !b[0]; b[2] = b[1]; b[0] = 1; "
                          "if (b[2]) b[0] = !b[0];")
        assert circ.ops == [
            {'type': 'cassign', 'target': 1, 'op': 'not', 'source': 0},
            {'type': 'cassign', 'target': 2, 'op': 'copy', 'source': 1},
            {'type': 'cassign', 'target': 0, 'op': 'set', 'value': 1},
            {'type': 'cassign', 'target': 0, 'op': 'not', 'source': 0, 'cond': [(2, 1)]},
        ]

    def test_unsupported_classical_expression_raises(self):
        with pytest.raises(QASMUnsupportedError, match="classical expression"):
            parse(H3 + "qubit[1] q; bit[3] b; b[0] = b[1] & b[2];")

    def test_undeclared_classical_bit_raises(self):
        with pytest.raises(QASMUnsupportedError, match="not declared"):
            parse(H3 + "qubit[1] q; bit[1] b; z[0] = !b[0];")


class TestClassicalControl:
    def test_single_statement_if(self):
        circ = parse(H3 + "qubit[2] q; bit[2] b; if (b[1]) x q[0]; h q[1];")
        assert circ.ops[0]['cond'] == [(1, 1)]
        assert 'cond' not in circ.ops[1]

    def test_block_if_with_nesting_and_negation(self):
        circ = parse(H3 + "qubit[3] q; bit[3] b; "
                          "if (b[0]) { x q[0]; if (!b[1]) { h q[1]; } y q[2]; } z q[0];")
        assert [(o['name'], o.get('cond')) for o in circ.ops] == [
            ('x', [(0, 1)]), ('h', [(0, 1), (1, 0)]), ('y', [(0, 1)]), ('z', None)]

    def test_comparison_forms(self):
        circ = parse(H3 + "qubit[1] q; bit[2] b; if (b[0] == 0) x q[0]; if (b[1] == 1) y q[0];")
        assert [o['cond'] for o in circ.ops] == [[(0, 0)], [(1, 1)]]

    def test_qasm2_register_comparison(self):
        circ = parse(H2 + "qreg q[1]; creg c[2]; if(c==2) x q[0];")
        assert circ.ops[0]['cond'] == [(0, 0), (1, 1)]

    def test_if_inside_a_for_loop_substitutes_the_loop_variable(self):
        circ = parse(H3 + "qubit[2] q; bit[2] b; for int i in [0:1] { if (b[i]) x q[i]; }")
        assert [(o['qubits'], o['cond']) for o in circ.ops] == [([0], [(0, 1)]), ([1], [(1, 1)])]

    def test_for_loop_inside_an_if_block(self):
        circ = parse(H3 + "qubit[2] q; bit[1] b; if (b[0]) { for int i in [0:1] { x q[i]; } }")
        assert [(o['qubits'], o['cond']) for o in circ.ops] == [([0], [(0, 1)]), ([1], [(0, 1)])]

    def test_conditional_measure_and_reset(self):
        circ = parse(H3 + "qubit[2] q; bit[2] b; if (b[0]) { b[1] = measure q[0]; reset q[0]; }")
        assert circ.ops == [{'type': 'measure', 'qubit': 0, 'cbit': 1, 'cond': [(0, 1)]},
                            {'type': 'reset', 'qubit': 0, 'cond': [(0, 1)]}]

    def test_range_expansion_keeps_the_condition(self):
        circ = parse(H3 + "qubit[3] q; bit[1] b; if (b[0]) h q[0:2];")
        assert [o['qubits'] for o in circ.ops] == [[0], [1]]
        assert all(o['cond'] == [(0, 1)] for o in circ.ops)

    def test_block_that_rewrites_its_own_condition_bit_is_refused(self):
        with pytest.raises(QASMUnsupportedError, match="writes its own condition bit"):
            parse(H3 + "qubit[1] q; bit[1] b; if (b[0]) { b[0] = !b[0]; x q[0]; }")

    def test_last_statement_may_rewrite_the_condition_bit(self):
        circ = parse(H3 + "qubit[1] q; bit[1] b; if (b[0]) { x q[0]; b[0] = !b[0]; }")
        assert [o['type'] for o in circ.ops] == ['gate', 'cassign']
        assert all(o['cond'] == [(0, 1)] for o in circ.ops)

    @pytest.mark.parametrize("src, fragment", [
        ("qubit[1] q; bit[2] b; if (b[0] && b[1]) x q[0];", "condition"),
        ("qubit[1] q; bit[1] b; if (z[0]) x q[0];", "condition"),
        ("qubit[1] q; bit[1] b; if (b[0]) { x q[0]; } else { y q[0]; }", "'else'"),
        ("qubit[1] q; bit[1] b; if (b[0] x q[0];", "unbalanced parentheses"),
        ("qubit[1] q; bit[1] b; if (b[0]) { x q[0];", "unbalanced braces"),
        ("qubit[1] q; bit[1] b; while (b[0]) { x q[0]; }", "'while' block"),
        ("qubit[1] q; def f() { x q[0]; } h q[0];", "'def' block"),
        ("qubit[2] q; for int i in [0:n] { h q[i]; }", "cannot be resolved"),
    ])
    def test_still_unsupported_in_extended_mode(self, src, fragment):
        with pytest.raises(QASMUnsupportedError, match=fragment):
            parse(H3 + src)


class TestCircuitApi:
    SRC = H3 + "qubit[2] q; bit[1] b; h q[0]; b[0] = measure q[0]; if (b[0]) x q[1];"

    def test_default_parser_still_refuses_the_same_circuit(self):
        with pytest.raises(QASMUnsupportedError):
            QASMParser().parse(self.SRC)

    def test_non_unitary_circuit_is_not_unitary_and_refuses_tuples_and_iteration(self):
        circ = parse(self.SRC)
        assert circ.is_unitary is False
        with pytest.raises(QASMUnsupportedError, match="measure"):
            circ.to_tuples()
        with pytest.raises(QASMUnsupportedError):
            list(circ)

    def test_conditional_gate_alone_refuses_tuples(self):
        circ = parse(H3 + "qubit[1] q; bit[1] b; if (b[0]) x q[0];")
        with pytest.raises(QASMUnsupportedError, match="conditional"):
            circ.to_tuples()

    def test_unitary_circuit_is_unchanged_in_extended_mode(self):
        src = H2 + "qreg q[2]; h q[0]; cx q[0],q[1]; rx(0.5) q[1];"
        ext, std = parse(src), QASMParser().parse(src)
        assert ext.ops == std.ops and ext.is_unitary and ext.to_tuples() == std.to_tuples()

    def test_validate_checks_qubits_and_classical_bits_of_every_op_type(self):
        ok, _ = QASMParser().validate(parse(self.SRC))
        assert ok
        bad_q = QASMCircuit(1, 1, [{'type': 'reset', 'qubit': 3}])
        bad_c = QASMCircuit(2, 1, [{'type': 'measure', 'qubit': 0, 'cbit': 4}])
        bad_cond = QASMCircuit(2, 1, [{'type': 'gate', 'name': 'x', 'qubits': [0], 'params': [],
                                       'cond': [(7, 1)]}])
        assert QASMParser().validate(bad_q) == (False, "Gate 'reset' at op[0] references qubit 3 but n_qubits=1.")
        assert QASMParser().validate(bad_c)[0] is False
        assert "classical bit 7" in QASMParser().validate(bad_cond)[1]
