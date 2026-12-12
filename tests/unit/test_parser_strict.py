"""
Strict-mode tests for QASMParser: a circuit is never run as a silently
partial one.

Before strict mode, `measure`, `reset`, `if`, `while`, `def`, `gphase`, an
unresolvable `for` loop and classical assignments were dropped without any
signal. In QASM 3, `b[0] = measure q[0];` was even read as a gate named
'b[0]' acting on qubit 0 and, for `b[1181] = ...`, raised n_qubits to 1182 on
a 36-qubit circuit. These tests use the constructs of a 36-qubit circuit with
mid-circuit measurements and classical conditions (HMR + conditional CZ).
"""
import pytest

from dense_evolution import QASMParser
from dense_evolution.circuits import QASMUnsupportedError

H2 = 'OPENQASM 2.0; include "qelib1.inc"; '
H3 = 'OPENQASM 3.0; include "stdgates.inc"; '


@pytest.mark.parametrize("src, fragment", [
    (H2 + "qreg q[2]; creg c[2]; h q[0]; measure q[0] -> c[0]; x q[0];", "mid-circuit measurement"),
    (H3 + "qubit[2] q; bit[2] b; h q[0]; b[0] = measure q[0]; x q[0];", "mid-circuit measurement"),
    (H2 + "qreg q[2]; creg c[2]; measure q -> c; x q[1];", "mid-circuit measurement"),
    (H2 + "qreg q[1]; x q[0]; reset q[0];", "'reset'"),
    (H3 + "qubit[2] q; bit[2] b; h q[0]; b[0] = measure q[0]; reset q[0];", "'reset'"),
    (H2 + "qreg q[2]; creg c[2]; if(c==1) x q[1];", "'if'"),
    (H3 + "qubit[20] q; bit[3] b; if (b[0]) cz q[18], q[19];", "'if'"),
    (H3 + "qubit[2] q; bit[1] b; if (b[0]) { x q[1]; }", "'if' block"),
    (H3 + "qubit[2] q; bit[1] b; while (b[0]) { x q[1]; }", "'while' block"),
    (H3 + "qubit[2] q; def f() { x q[0]; } h q[1];", "'def' block"),
    (H3 + "qubit[3] q; for int i in [0:n] { h q[i]; }", "bounds that cannot be resolved"),
    (H3 + "qubit[2] q; gphase(pi); h q[0];", "'gphase'"),
    (H3 + "qubit[2] q; bit[2] b; b[0] = !b[0]; h q[0];", "classical assignment"),
    (H2 + "qreg q[2]; h r[0];", "register 'r' is not declared"),
    (H2 + "qreg q[2]; h q[5];", "outside a declared register"),
    (H2 + "qreg q[2]; h q[0:5];", "outside a declared register"),
    (H2 + "qreg q[2]; rx(0.5 q[0]; h q[1];", "cannot be parsed"),
    (H3 + "qubit[2] q; for int i in [0:1] { h q[i];", "unbalanced braces"),
])
def test_unsupported_construct_raises(src, fragment):
    with pytest.raises(QASMUnsupportedError, match=fragment):
        QASMParser().parse(src)


def test_error_is_a_notimplementederror_and_names_the_escape_hatch():
    with pytest.raises(NotImplementedError, match=r"strict=False"):
        QASMParser().parse(H2 + "qreg q[2]; creg c[2]; if(c==1) x q[1];")


def test_error_quotes_the_offending_statement():
    with pytest.raises(QASMUnsupportedError, match=r"if \(b\[7\]\) cz q\[1\], q\[2\]"):
        QASMParser().parse(H3 + "qubit[4] q; bit[8] b; if (b[7]) cz q[1], q[2];")


def test_hmr_pattern_of_the_36_qubit_circuit_raises():
    # HMR q b  ==  h q; b = measure q; reset q   (then CZ ... if b)
    src = H3 + "qubit[36] q; bit[2142] b; x q[22]; h q[22]; b[0] = measure q[22]; reset q[22];"
    with pytest.raises(QASMUnsupportedError, match="'reset'"):
        QASMParser().parse(src)


class TestStrictAcceptsWhatIsSafe:
    def test_final_measurement_of_a_register_is_accepted(self):
        circ = QASMParser().parse(H2 + "qreg q[2]; creg c[2]; h q[0]; cx q[0],q[1]; measure q -> c;")
        assert [op['name'] for op in circ.ops] == ['h', 'cx']
        assert circ.n_qubits == 2 and circ.n_cbits == 2

    def test_final_measurement_qasm3_assignment_is_accepted(self):
        circ = QASMParser().parse(H3 + "qubit[2] q; bit[2] b; h q[0]; b[0] = measure q[0];")
        assert [op['name'] for op in circ.ops] == ['h']

    def test_gate_on_another_qubit_after_a_measurement_is_accepted(self):
        circ = QASMParser().parse(H2 + "qreg q[2]; creg c[2]; measure q[0] -> c[0]; h q[1];")
        assert [(op['name'], op['qubits']) for op in circ.ops] == [('h', [1])]

    def test_bare_measure_without_target_is_accepted_when_final(self):
        circ = QASMParser().parse(H3 + "qubit[2] q; h q[0]; measure q;")
        assert [op['name'] for op in circ.ops] == ['h']

    def test_resolvable_for_loop_and_int_declaration_still_unroll(self):
        circ = QASMParser().parse(H3 + "int n = 3; qubit[3] q; for int i in [0:n-1] { h q[i]; }")
        assert [op['qubits'] for op in circ.ops] == [[0], [1], [2]]

    def test_circuit_without_register_declarations_still_parses(self):
        circ = QASMParser().parse("h q[0]; cx q[0], q[1];")
        assert [op['name'] for op in circ.ops] == ['h', 'cx']

    def test_barrier_and_include_are_harmless(self):
        circ = QASMParser().parse(H2 + "qreg q[2]; h q[0]; barrier q; cx q[0],q[1];")
        assert [op['name'] for op in circ.ops] == ['h', 'cx']


class TestAssignmentNoLongerInflatesTheQubitCount:
    SRC = H3 + "qubit[36] q; bit[2142] b; x q[22]; cx q[20], q[21]; b[1181] = measure q[5];"

    def test_strict_counts_36_qubits(self):
        circ = QASMParser().parse(self.SRC)
        assert circ.n_qubits == 36 and circ.n_cbits == 2142
        assert [op['name'] for op in circ.ops] == ['x', 'cx']

    def test_lenient_no_ghost_gate_and_36_qubits(self):
        circ = QASMParser(strict=False).parse(self.SRC)
        assert circ.n_qubits == 36
        assert [op['name'] for op in circ.ops] == ['x', 'cx']


class TestLenientModeKeepsTheOldBehaviour:
    def test_if_statement_and_block_are_dropped(self):
        circ = QASMParser(strict=False).parse(
            H3 + "qubit[2] q; bit[1] b; if (b[0]) x q[0]; if (b[0]) { y q[0]; } h q[1];")
        assert [(op['name'], op['qubits']) for op in circ.ops] == [('h', [1])]

    def test_reset_and_gphase_are_dropped(self):
        circ = QASMParser(strict=False).parse(H3 + "qubit[2] q; x q[0]; reset q[0]; gphase(pi); h q[1];")
        assert [op['name'] for op in circ.ops] == ['x', 'h']

    def test_mid_circuit_measure_is_dropped(self):
        circ = QASMParser(strict=False).parse(
            H2 + "qreg q[2]; creg c[2]; h q[0]; measure q[0] -> c[0]; x q[0];")
        assert [op['name'] for op in circ.ops] == ['h', 'x']
