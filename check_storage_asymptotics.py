"""Exact checks for "The minimum storage support at half replication".

Everything is done in integer or rational arithmetic with the standard
library.  Three things are checked.

1. The chain of Section 4 with the digits of Section 5.  For each M the
   program builds the integer matrix C and the vectors w and c, checks
   C w = 2, C^T c = 2, positivity, the sparse/full row condition and the
   parity condition of Lemma 3.1, and then carries out the conversion of
   Lemma 3.1.  For small M the resulting family of M-subsets of 2M+1
   points is written out and every load is computed from the definition.
   For large M the same sign matrix is checked with row multiplicities.
2. The same for the chain of Section 6 (unequal groups, binary digits).
3. The recursion of Lemma 7.1, by writing out every design for
   1 <= M <= 40 and 0 <= a <= M.

Run:  python3 -B check_storage_asymptotics.py
"""
from fractions import Fraction
import random

# ----------------------------------------------------------------- Hadamard


def kron(A, B):
    return [[a * b for a in ra for b in rb] for ra in A for rb in B]


def sylvester(h):
    H = [[1]]
    while len(H) < h:
        H = kron([[1, 1], [1, -1]], H)
    assert len(H) == h
    return H


def paley12():
    squares = {(x * x) % 11 for x in range(1, 11)}

    def chi(x):
        return 0 if x % 11 == 0 else (1 if x % 11 in squares else -1)

    H = [[1] * 12]
    for i in range(11):
        H.append([1] + [chi(i - j) - (1 if i == j else 0) for j in range(11)])
    return H


_cache = {}


def hadamard(h):
    """A Hadamard matrix of order h = 2^a 12^b, checked once."""
    if h not in _cache:
        m, b = h, 0
        while m % 3 == 0:
            m //= 12
            b += 1
        H = sylvester(m)
        for _ in range(b):
            H = kron(H, paley12())
        assert len(H) == h and all(abs(x) == 1 for r in H for x in r)
        masks = [sum(1 << k for k, x in enumerate(r) if x == -1) for r in H]
        for i in range(h):
            for j in range(i):
                assert bin(masks[i] ^ masks[j]).count("1") * 2 == h
        _cache[h] = H
    return _cache[h]

# -------------------------------------------------------------------- chain


class Chain:
    """The linear system of Section 4 (binary=False) or Section 6 (binary=True).

    lengths[g] is the number of indices in group g and orders[g] the order of
    its Hadamard matrix.  The indices are 1..l and s = l + 1.
    """

    def __init__(self, orders, lengths, t, binary):
        self.orders, self.lengths, self.t, self.binary = orders, lengths, t, binary
        self.l = sum(lengths)
        self.s = s = self.l + 1
        self.star = (lengths[-1] % 2 == 1)
        assert all(k % 2 == 0 for k in lengths[:-1])
        assert all(h % 8 == 0 for h in orders)
        self.H = [hadamard(h) for h in orders]
        self.off = [sum(orders[:g]) for g in range(len(orders))]
        self.ny = sum(orders)
        self.grp, self.pos, self.first, self.last = {}, {}, [], []
        i = 0
        for g, k in enumerate(lengths):
            assert 1 <= k <= orders[g] - (k % 2)
            self.first.append(i + 1)
            self.last.append(i + k)
            for p in range(k):
                i += 1
                self.grp[i], self.pos[i] = g, p
        self.F, self.L = set(self.first), set(self.last)
        self.b = {i: orders[self.grp[i]] // 4 for i in range(1, s)}
        # the reverse recursion does not depend on the digits
        R = [0] * (s + 2)
        R[s] = 1
        for i in range(s - 1, 0, -1):
            R[i] = 1 + (2 * self.b[i] if i in self.L else 0) + self.b[i] * R[i + 1]
        assert all(R[i] % 2 == 1 for i in range(1, s + 1))
        self.R = R
        self.beta = [0, 1] + [1 + (2 * self.b[i - 1] if (i - 1) in self.F else 0)
                              for i in range(2, s + 1)]
        dTe = sum(orders[g] for g, k in enumerate(lengths) if k == 1)
        fixed_u = (2 ** t - 1) if binary else t
        self.T = fixed_u + (1 if self.star else 0) + dTe + sum(
            self.beta[i] * R[i] for i in range(1, s + 1))

    def col(self, g, p):
        return [self.H[g][j][p] for j in range(self.orders[g])]

    def v(self, i):
        return self.grp[i], self.col(self.grp[i], self.pos[i])

    def digits(self, M):
        rem = M - self.T
        assert rem >= 0
        a = [0]
        for i in range(1, self.s + 1):
            a.append(rem // self.R[i])
            rem %= self.R[i]
        assert rem == 0
        return a

    def build(self, a):
        """Return C, 2w, c and the column groups."""
        t, s, ny = self.t, self.s, self.ny
        star = 1 if self.star else 0
        n = t + s + star + ny
        U, X, XS, Y = 0, t, t + s, t + s + star       # offsets of rows and columns
        if self.binary:
            assert all(a[i] < 2 ** t for i in range(1, s + 1))
            A = [None] + [[(a[i] >> j) & 1 for j in range(t)] for i in range(1, s + 1)]
            u = [2 ** j for j in range(t)]
        else:
            assert all(a[i] <= t for i in range(1, s + 1))
            A = [None] + [[1 if j < a[i] else 0 for j in range(t)] for i in range(1, s + 1)]
            u = [1] * t
        d, e = [0] * ny, [0] * ny
        for g in range(len(self.orders)):
            for j, val in enumerate(self.v(self.first[g])[1]):
                d[self.off[g] + j] = val
            for j, val in enumerate(self.v(self.last[g])[1]):
                e[self.off[g] + j] = val
        C = [[0] * n for _ in range(n)]
        for j in range(t):                              # equations for u
            C[U + j][U + j] = 2
            if self.binary:
                for k in range(j):
                    C[U + j][U + k] = -2
        for i in range(1, s + 1):                       # equations for x
            r = X + i - 1
            C[r][X + i - 1] = 2
            for j in range(t):
                C[r][U + j] = -2 * A[i][j]
            if i > 1:
                g, vec = self.v(i - 1)
                for j, val in enumerate(vec):
                    C[r][Y + self.off[g] + j] = -val * e[self.off[g] + j]
        glast = len(self.orders) - 1
        if star:                                        # the starred equation
            vstar = self.col(glast, self.lengths[glast])
            C[XS][XS] = 2
            for j, val in enumerate(vstar):
                C[XS][Y + self.off[glast] + j] = -val * e[self.off[glast] + j]
        for i in range(1, s):                           # equations for y
            g, vec = self.v(i)
            for j, val in enumerate(vec):
                C[Y + self.off[g] + j][X + i - 1] = -val * d[self.off[g] + j]
        for j in range(ny):
            C[Y + j][Y + j] = 2 * d[j] * e[j]
        # forward solution, doubled
        x = [0] * (s + 1)
        for i in range(1, s + 1):
            x[i] = self.beta[i] + a[i] + (self.b[i - 1] * x[i - 1] if i > 1 else 0)
        y2 = [2 * dj for dj in d]
        for i in range(1, s):
            g, vec = self.v(i)
            for j, val in enumerate(vec):
                y2[self.off[g] + j] += val * x[i]
        w2 = [2 * v for v in u + x[1:] + ([1] if star else [])]
        w2 += [e[j] * y2[j] for j in range(ny)]
        # transpose solution
        R = self.R
        z2 = [2 * ej for ej in e]
        for i in range(1, s):
            g, vec = self.v(i)
            for j, val in enumerate(vec):
                z2[self.off[g] + j] += val * R[i + 1]
        if star:
            for j, val in enumerate(vstar):
                z2[self.off[glast] + j] += val
        assert all(val % 2 == 0 for val in z2)
        ATR = [sum(A[i][j] * R[i] for i in range(1, s + 1)) for j in range(t)]
        if self.binary:
            P, tail = [0] * t, 0
            for j in range(t - 1, -1, -1):
                P[j] = 1 + ATR[j] + tail
                tail += P[j]
        else:
            P = [1 + val for val in ATR]
        c = P + R[1:s + 1] + ([1] if star else []) + [d[j] * z2[j] // 2 for j in range(ny)]
        groups = [[U + j] for j in range(t)] if self.binary else [list(range(U, U + t))]
        for g in range(len(self.orders)):
            groups.append([X + i - 1 for i in range(1, s) if self.grp[i] == g])
        groups.append([X + s - 1] + ([XS] if star else []))
        for g in range(len(self.orders)):
            groups.append([Y + self.off[g] + j for j in range(self.orders[g])])
        return C, w2, c, groups


def check_system(C, w2, c, groups):
    """The hypotheses of Lemma 3.1.  Returns M and the kind of each row in each group."""
    n = len(C)
    assert sorted(j for G in groups for j in G) == list(range(n))
    assert all(G for G in groups)
    assert all(x > 0 for x in w2) and all(x > 0 for x in c)
    for i in range(n):
        assert sum(x * y for x, y in zip(C[i], w2) if x) == 4
    for j in range(n):
        assert sum(C[i][j] * c[i] for i in range(n) if C[i][j]) == 2
    M = sum(c)
    assert 2 * M == sum(w2)
    kinds = []
    for G in groups:
        kind, full_sum = [], 0
        for i in range(n):
            vals = {C[i][j] for j in G}
            if vals <= {0, 2}:
                kind.append(1)
            elif vals <= {0, -2}:
                kind.append(-1)
            else:
                assert vals <= {1, -1}
                kind.append(0)
                full_sum += c[i]
        assert full_sum % 2 == 0
        kinds.append(kind)
    return M, kinds


def lift(C, w2, c, groups, M, kinds, explicit):
    """The conversion of Lemma 3.1, carried out with row multiplicities.

    Weights are multiplied by 4 to stay in the integers.  Returns the number
    of columns; with explicit=True the M-subsets are written out, repeated
    sets are merged, the loads are computed from the definition and the
    number of distinct sets is returned."""
    n, ng = len(C), len(groups)
    ncol = n + 2 * ng + 1
    wt = [2 * x for x in w2]
    for G in groups:
        W2 = sum(w2[j] for j in G)
        wt += [W2, W2]
    wt.append(4)
    first_half, A = {}, []
    for g in range(ng):
        need = sum(c[i] for i in range(n) if kinds[g][i] == 0) // 2
        for i in range(n):
            if kinds[g][i] == 0:
                first_half[(g, i)] = min(c[i], need)
                need -= first_half[(g, i)]
        assert need == 0
        A.append(sum(kinds[g][i] * c[i] for i in range(n)))
    classes = []                                   # (multiplicity, row of signs)
    for i in range(n):
        full = [g for g in range(ng) if kinds[g][i] == 0]
        assert len(full) <= 1
        variants = [(c[i], 0)]
        if full:
            p = first_half[(full[0], i)]
            variants = [(p, 1), (c[i] - p, -1)]
        for mult, choice in variants:
            if mult == 0:
                continue
            row = [0] * ncol
            for g, G in enumerate(groups):
                eps = kinds[g][i]
                for j in G:
                    row[j] = C[i][j] - eps
                row[n + 2 * g] = eps if eps else choice
                row[n + 2 * g + 1] = eps if eps else -choice
            row[-1] = -1
            classes.append((mult, row))
    assert sum(m for m, _ in classes) == M
    k = []
    for g in range(ng):
        assert (M + 2 - A[g]) % 2 == 0 and abs(A[g]) <= M
        k.append((M + 2 - A[g]) // 2)
    cuts = sorted(set(k) | {0, M + 1})
    for lo, hi in zip(cuts, cuts[1:]):
        row = [0] * ncol
        for g, G in enumerate(groups):
            sg = 1 if lo < k[g] else -1
            for j in G:
                row[j] = -sg
            row[n + 2 * g] = row[n + 2 * g + 1] = sg
        row[-1] = 1
        classes.append((hi - lo, row))
    assert sum(m for m, _ in classes) == 2 * M + 1
    assert all(abs(x) == 1 for _, row in classes for x in row)
    assert all(x > 0 for x in wt) and sum(wt) == 4 * (2 * M + 1)
    for j in range(ncol):
        assert sum(m * row[j] for m, row in classes) == 1
        assert sum(m for m, row in classes if row[j] == -1) == M
    for _, row in classes:
        assert sum(x * y for x, y in zip(wt, row)) == 4
    if not explicit:
        return ncol
    rows = [row for m, row in classes for _ in range(m)]
    sets = {}
    for j in range(ncol):
        S = frozenset(i for i, row in enumerate(rows) if row[j] == -1)
        assert len(S) == M
        sets[S] = sets.get(S, 0) + Fraction(wt[j], 4 * M)
    load = [Fraction(0)] * (2 * M + 1)
    for S, x in sets.items():
        assert x > 0
        for i in S:
            load[i] += x
    assert all(x == 1 for x in load)
    return len(sets)

# ------------------------------------------------------- Sections 4 and 5


def radix_chain(M, b):
    assert b >= 4 and b & (b - 1) == 0 and M >= 44 * b + 1
    s = 2
    while M - 28 * b - 1 >= 16 * b ** s:
        s += 1
    assert 16 * b ** (s - 1) <= M - 28 * b - 1 < 16 * b ** s
    h, t = 4 * b, 24 * b
    q, rest = divmod(s - 1, h)
    lengths = [h] * q + ([rest] if rest else [])
    ch = Chain([h] * len(lengths), lengths, t, binary=False)
    assert b ** (s - 1) <= ch.R[1] <= 4 * b ** (s - 1) and ch.T <= M
    a = ch.digits(M)
    assert a[1] < 24 * b and all(a[i] <= 3 * b for i in range(2, s + 1))
    return ch, a


def test_radix(M, b, explicit=False):
    ch, a = radix_chain(M, b)
    C, w2, c, groups = ch.build(a)
    M2, kinds = check_system(C, w2, c, groups)
    assert M2 == M
    q = len(ch.lengths)
    count = lift(C, w2, c, groups, M, kinds, explicit)
    bound = ch.s + q * 4 * b + (1 if ch.star else 0) + 24 * b + 4 * q + 5
    assert count <= bound and len(C) + 2 * len(groups) + 1 == bound
    return ch.s, bound, count

# ---------------------------------------------------------------- Section 6


ORDERS = sorted(2 ** a * 12 ** b for a in range(12) for b in range(4)
                if 16 <= 2 ** a * 12 ** b <= 2048)


def precision_chain(M):
    Q = Fraction(M, 32)
    lengths = []
    while Q >= 4 ** 16:
        h = max(h for h in ORDERS if (h // 4) ** h <= Q)
        assert h < ORDERS[-1]
        lengths.append(h)
        Q /= (h // 4) ** h
    l = sum(lengths)
    P = 1
    for h in lengths:
        P *= (h // 4) ** h
    assert 32 * P <= M < 32 * 4 ** 16 * P
    t = 1
    while 2 ** t <= 32 * 4 ** 16 + 3 * l + 1:
        t += 1
    ch = Chain(lengths, lengths, t, binary=True)
    assert P <= ch.R[1] <= 4 * P
    return ch, P


def test_precision(M):
    ch, P = precision_chain(M)
    if ch.T > M:
        return None
    a = ch.digits(M)
    assert a[1] < 32 * 4 ** 16
    assert all(a[i + 1] <= 3 * ch.b[i] for i in range(1, ch.s))
    C, w2, c, groups = ch.build(a)
    M2, kinds = check_system(C, w2, c, groups)
    assert M2 == M
    count = lift(C, w2, c, groups, M, kinds, explicit=False)
    q = len(ch.lengths)
    assert count == ch.s + ch.l + ch.t + 2 * (2 * q + ch.t + 1) + 1
    return ch.lengths, count

# ---------------------------------------------------------------- Section 7


def sign_design(M, a):
    """A sign matrix on 2M+a rows whose columns sum to a, with weights that sum
    to 2M+a and give every row the weighted sum a, by the recursion of Lemma 7.1."""
    if a == 0:
        return [[-1, 1]] * M + [[1, -1]] * M, [M, M]
    q, r = divmod(M, a)
    Q0, wq = sign_design(a, r)
    p = 2 * a + r
    if q == 1:
        rows = [[-x for x in row] + [1] for row in Q0]
        rows += [[1] * len(wq) + [-1]] * M
        return rows, wq + [M]
    B0, wb = ([[1]], [1]) if q == 2 else sign_design(q - 2, 1)
    B = [row for row in B0 for _ in range(a)]
    wb = [a * x for x in wb]
    Q = [[-x for x in row] for row in Q0]
    u = [row[0] for row in B]
    v = B[0]
    nq = len(wq)
    rows = [B[i] + [u[i]] + [-u[i]] * nq for i in range(len(B))]
    rows += [v + [-1] + [1] * nq for _ in range(p)]
    rows += [[-x for x in v] + [1] + Q[k] for k in range(p)]
    return rows, wb + [p] + wq


def bound_T(M, a):
    if a == 0:
        return 2
    q, r = divmod(M, a)
    return 1 + bound_T(a, r) + (0 if q == 1 else (1 if q == 2 else bound_T(q - 2, 1)))


def test_euclid(M, a):
    rows, wt = sign_design(M, a)
    N, ncol = 2 * M + a, len(wt)
    assert len(rows) == N
    assert all(len(r) == ncol and all(abs(x) == 1 for x in r) for r in rows)
    assert all(x > 0 for x in wt) and sum(wt) == N
    assert all(sum(r[j] for r in rows) == a for j in range(ncol))
    assert all(sum(x * y for x, y in zip(r, wt)) == a for r in rows)
    sets = {}
    for j in range(ncol):
        S = frozenset(i for i in range(N) if rows[i][j] == -1)
        assert len(S) == M
        sets[S] = sets.get(S, 0) + Fraction(wt[j], M)
    for i in range(N):
        assert sum(x for S, x in sets.items() if i in S) == 1
    assert ncol == bound_T(M, a)
    return len(sets)

# -------------------------------------------------------------------- main


def main():
    rng = random.Random(20261215)

    # the smallest instance of the chain: b = 4, s = 2, all digits zero
    ch = Chain([16], [1], 96, binary=False)
    assert ch.R[1:3] == [13, 1] and ch.T == 135
    a = ch.digits(135)
    assert a == [0, 0, 0]
    C, w2, c, groups = ch.build(a)
    M, kinds = check_system(C, w2, c, groups)
    assert M == 135 and len(C) == 115 and len(groups) == 4
    count = lift(C, w2, c, groups, M, kinds, explicit=True)
    print("Example 4.2: a (271,135)-design with %d distinct blocks (bound 124)" % count)

    explicit = list(range(177, 420)) + [500, 777, 1000, 1500]
    for M in explicit:
        test_radix(M, 4, explicit=True)
    print("Sections 3-5, b = 4: %d values of M from 177 to 1500, "
          "every subset written out and every load computed" % len(explicit))

    n = 0
    for M in range(177, 6000, 7):
        test_radix(M, 4)
        n += 1
    for b in (4, 8, 16):
        for target in (1, 2, 3, 4 * b - 1, 4 * b, 4 * b + 1, 4 * b + 2, 8 * b + 3):
            for _ in range(2):
                M = 28 * b + 1 + rng.randrange(16 * b ** target, 16 * b ** (target + 1))
                s, bound, count = test_radix(M, b)
                assert s == target + 1
                n += 1
    for bits in (200, 400, 700):
        M = rng.getrandbits(bits) | (1 << (bits - 1))
        s, bound, count = test_radix(M, 8)
        print("  b = 8, M of %d bits: s = %d, %d blocks" % (bits, s, bound))
        n += 1
    print("Sections 3-5: %d further values of M checked with row multiplicities" % n)

    done, skipped = 0, 0
    for bits in (40, 50, 60, 69, 80, 100, 150, 200, 300, 400, 600, 900, 1301):
        for _ in range(2):
            M = rng.getrandbits(bits) | (1 << (bits - 1))
            res = test_precision(M)
            if res is None:
                skipped += 1
                continue
            done += 1
            print("  Section 6, M of %d bits: groups %s, %d blocks" % (bits, res[0], res[1]))
    print("Section 6: %d values of M checked, %d skipped because T > M" % (done, skipped))

    known = {2: 4, 3: 5, 4: 5, 5: 6, 6: 6}       # eta(2M+1, M) for M <= 6
    pairs = 0
    for M in range(1, 41):
        for a in range(0, M + 1):
            count = test_euclid(M, a)
            pairs += 1
            if a == 1 and M in known:
                assert count >= known[M]
    print("Lemma 7.1: %d pairs (M, a) with M <= 40 written out and checked" % pairs)
    print("all checks passed")


if __name__ == "__main__":
    main()
