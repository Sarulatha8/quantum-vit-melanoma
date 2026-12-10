"""Numerical checks of the closed-form four-qubit layer (manuscript Appendix B, Table B1).

Circuit: each qubit starts in |0>, gets RY(x_i) then RZ(x_i) (angle = backbone feature),
then a CNOT chain 0->1, 1->2, 2->3; the output is z = <Z0 Z1 Z2 Z3>.
Claim: z = cos(x_1) * cos(x_3).

Run:  python quantum_layer_checks.py            (numpy only)
      python quantum_layer_checks.py --qiskit   (also cross-checks with Qiskit, if installed)
Angles are drawn uniformly from [-3, 3]; the seed is fixed so the output is reproducible.
"""
import argparse
import numpy as np

N = 4


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], complex)


def rz(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]], complex)


def apply_1q(state, U, q):
    state = state.reshape([2] * N)
    state = np.moveaxis(np.tensordot(U, state, axes=([1], [q])), 0, q)
    return state.reshape(-1)


def apply_cx(state, c, t):
    st = state.reshape([2] * N).copy()
    idx = [slice(None)] * N
    idx[c] = 1
    sub = st[tuple(idx)]
    t_ax = t if t < c else t - 1
    st[tuple(idx)] = np.flip(sub, axis=t_ax)
    return st.reshape(-1)


def prepare(x, phi=None, cnot=True):
    phi = x if phi is None else phi
    psi = np.zeros(2 ** N, complex)
    psi[0] = 1
    for i in range(N):
        psi = apply_1q(psi, rz(phi[i]) @ ry(x[i]), i)
    if cnot:
        for c, t in ((0, 1), (1, 2), (2, 3)):
            psi = apply_cx(psi, c, t)
    return psi


def zzzz(psi):
    signs = np.array([(-1) ** bin(k).count("1") for k in range(2 ** N)])
    return float(np.real(np.sum(signs * np.abs(psi) ** 2)))


def z_of(x, phi=None):
    return zzzz(prepare(x, phi))


def entropy_q0(psi):
    m = psi.reshape(2, -1)
    p = np.clip(np.linalg.svd(m, compute_uv=False) ** 2, 1e-300, 1)
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qiskit", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    # 1. closed form (angle used for both RY and RZ, as in the model; also independent RZ angles)
    err = max(abs(z_of(x) - np.cos(x[1]) * np.cos(x[3])) for x in rng.uniform(-3, 3, (500, 4)))
    err_ind = max(abs(z_of(x, p) - np.cos(x[1]) * np.cos(x[3]))
                  for x, p in zip(rng.uniform(-3, 3, (500, 4)), rng.uniform(-3, 3, (500, 4))))
    print(f"1. closed form z = cos(x1)cos(x3): max abs error, 500 angle sets = {err:.2e}"
          f" (independent RZ angles: {err_ind:.2e})")

    # 2. sensitivity, central differences, 200 draws
    h = 1e-5
    sens = np.zeros(4)
    for x in rng.uniform(-3, 3, (200, 4)):
        for i in range(4):
            d = np.zeros(4); d[i] = h
            sens[i] += abs(z_of(x + d) - z_of(x - d)) / (2 * h)
    print("2. mean |dz/dx_i|, central differences, 200 draws =", np.round(sens / 200, 3))

    # 3. invariance to x0, x2
    inv = 0.0
    for x in rng.uniform(-3, 3, (200, 4)):
        y = x.copy(); y[[0, 2]] = rng.uniform(-3, 3, 2)
        inv = max(inv, abs(z_of(x) - z_of(y)))
    print(f"3. change in z when x0 and x2 are altered: max = {inv:.2e}")

    # 4. Fourier content in (x1, x3), x0 and x2 fixed at random values
    M = 16
    g = 2 * np.pi * np.arange(M) / M
    base = rng.uniform(-3, 3, 4)
    grid = np.zeros((M, M))
    for i, u in enumerate(g):
        for j, v in enumerate(g):
            x = base.copy(); x[1] = u; x[3] = v
            grid[i, j] = z_of(x)
    F = np.fft.fft2(grid) / M ** 2
    nz = [(int(np.fft.fftfreq(M, 1 / M)[i]), int(np.fft.fftfreq(M, 1 / M)[j]))
          for i in range(M) for j in range(M) if abs(F[i, j]) > 1e-10]
    print("4. non-zero 2-D frequencies (k1,k3):", sorted(nz))

    # 5/6. entanglement of qubit 0 with the rest, before and after the CNOT chain
    xs = rng.uniform(-3, 3, (200, 4))
    before = [entropy_q0(prepare(x, cnot=False)) for x in xs]
    after = [entropy_q0(prepare(x, cnot=True)) for x in xs]
    print(f"5. entropy before CNOT chain: max over 200 draws = {max(before):.1e} bits")
    print(f"6. entropy after CNOT chain: mean = {np.mean(after):.2f}, max = {max(after):.2f} bits")

    # 7. finite-shot noise
    for S in (1000, 10000):
        print(f"7. largest standard error of z from S={S} shots (1/sqrt(S)) = {1 / np.sqrt(S):.3f}")

    if a.qiskit:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector, SparsePauliOp
        worst = 0.0
        for x in rng.uniform(-3, 3, (200, 4)):
            qc = QuantumCircuit(4)
            for i in range(4):
                qc.ry(x[i], i); qc.rz(x[i], i)
            qc.cx(0, 1); qc.cx(1, 2); qc.cx(2, 3)
            zq = Statevector(qc).expectation_value(SparsePauliOp("ZZZZ")).real
            worst = max(worst, abs(zq - z_of(x)), abs(zq - np.cos(x[1]) * np.cos(x[3])))
        print(f"8. Qiskit cross-check, 200 angle sets: max abs difference = {worst:.2e}")


if __name__ == "__main__":
    main()
