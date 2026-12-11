"""
    Moment hierarchy utilities for CRNSim.

    Builds the unclosed moment ODEs of a CRN, applies a closure (mean-field
    for first order, cumulant for higher orders), and lambdifies the result
    into a NumPy function suitable for solve_ivp.
"""
import numpy as np
import sympy as sp
from math import factorial

def _moment_label(c, species):
    """
    Human-readable label for a moment tuple c.

    Parameters
    ----------
    c : tuple of int
        The moment multi-index, e.g. (1, 0, 2) for <n_S n_R^2>.
    species : list of str
        The species names, in the same order as the entries of c.

    Returns
    -------
    str
        The moment label, e.g. "⟨n_S n_R^2⟩", or "1" for the trivial
        moment c = (0, 0, 0).
    """
    parts = []
    for a, cw in enumerate(c):
        # Skip species that do not appear in this moment
        if cw == 0:
            continue
        name = species[a]
        # Omit the exponent when it is 1 (e.g. "n_S" rather than "n_S^1")
        parts.append(f"n_{name}" if cw == 1 else f"n_{name}^{cw}")
    # Join with spaces; the trivial moment (all zeros) prints as '1'
    return "⟨" + " ".join(parts) + "⟩" if parts else "1"

def _moment_symbol(c, species, power_form=False):
    """
    Symbol representing a moment as a sympy Symbol with a LaTeX name.

    Parameters
    ----------
    c : tuple of int
        The moment multi-index, e.g. (1, 0, 2).
    species : list of str
        The species names, in the same order as the entries of c.
    power_form : bool
        If True, the symbol denotes the power moment
        <prod_w n_w^{c_w}>; if False, the falling-factorial moment
        <prod_w (n_w)_{c_w}>.

    Returns
    -------
    sympy.Symbol or sympy.Integer
        The symbol, or Integer(1) for the trivial moment c = (0, ..., 0).
    """
    if sum(c) == 0:
        return sp.Integer(1)

    latex_parts = []
    for a, cw in enumerate(c):
        if cw == 0:
            continue
        sp_name = species[a]
        if power_form:
            latex_parts.append(
                f"n_{{{sp_name}}}" if cw == 1 else f"n_{{{sp_name}}}^{{{cw}}}"
            )
        else:
            latex_parts.append(
                f"n_{{{sp_name}}}" if cw == 1 else f"(n_{{{sp_name}}})_{{{cw}}}"
            )

    # The exact LaTeX string for the moment
    latex_str = r"\langle " + " ".join(latex_parts) + r" \rangle"

    # Use a dummy name and assign the latex string directly
    return sp.Symbol(latex_str, positive=True)

def _enumerate_moments(M, max_order):
    """
    Enumerate all moment tuples c in Z_{>=0}^M with sum(c) <= max_order.

    Parameters
    ----------
    M : int
        Number of species.
    max_order : int
        Maximum total order |c| = sum(c).

    Returns
    -------
    list of tuple of int
        All moment tuples, ordered by increasing total order.
    """
    out = []
    # Recursively build tuples of length M by choosing the exponent of
    # each species in turn. The last species is fixed by the constraint
    # that the total sum equals the target order d.
    def rec(remaining, cur, depth):
        # Base case: the last species gets whatever is left
        if depth == M - 1:
            out.append(tuple(cur + [remaining]))
            return
        # Recursive case: choose the exponent of species "depth", then
        # recurse with the remaining budget
        for i in range(remaining + 1):
            rec(remaining - i, cur + [i], depth + 1)
    # Enumerate across all target total orders
    for d in range(max_order + 1):
        rec(d, [], 0)
    return out

def _build_unclosed_moment_odes(crn, moment):
    """
    Build the unclosed moment ODEs directly from the CRN.

    For each moment c and each reaction (q_r -> q_p) with rate z_k, the
    contribution to d<n^c>/dt is:

        z_k * E[ prod_a binom(n_a, qr_a) * (prod_a (n_a + delta_a)^{c_a}
                                            - prod_a n_a^{c_a}) ]

    where delta = q_p - q_r. This is a polynomial in n of degree
    |c| + |q_r|, which we expand symbolically (in local symbols, not
    stored) and then convert to integer moment tuples.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network.
    moment : int
        Maximum total order of the moment equations to generate.

    Returns
    -------
    dict
        Maps each moment tuple c (with sum(c) <= moment) to a dict
        { c' : sympy coefficient } where each c' is a moment tuple and
        the coefficients are symbolic (z0, z1, ...).
    """
    M = crn.M
    # Symbolic rate constants z_k, one per reaction.
    z = [sp.Symbol(f"z{i}") for i in range(crn.s)]
    # Local symbolic variables for the occupation numbers n_a. These are
    # used only to expand polynomials; they are never stored or exposed.
    n_sym = [sp.Symbol(f"n_{crn.species[a]}") for a in range(M)]

    targets = _enumerate_moments(M, moment)
    derivs = {}

    for c in targets:
        # The trivial moment <1> is a constant: its derivative is 0.
        if sum(c) == 0:
            derivs[c] = {}
            continue

        d_c = {}

        for (i_r, i_p, k_idx) in crn.reactions:
            qr = crn.complex_vectors[i_r]
            qp = crn.complex_vectors[i_p]
            delta = tuple(int(qp[a]) - int(qr[a]) for a in range(M))

            # Shift term: (n + delta)^c - n^c
            # Multiply the shifted factors species by species, then
            # subtract the unshifted product. Only species with c_a > 0
            # contribute to this product.
            prod_shifted = sp.Integer(1)
            for a in range(M):
                if c[a] == 0:
                    continue
                prod_shifted *= sp.expand((n_sym[a] + delta[a])**c[a])
            prod_original = sp.Integer(1)
            for a in range(M):
                if c[a] > 0:
                    prod_original *= n_sym[a]**c[a]
            shift_expr = prod_shifted - prod_original

            # Propensity factor: prod_a binom(n_a, qr_a)
            # binom(n, k) = n (n-1) ... (n-k+1) / k!
            prop_expr = sp.Integer(1)
            for a in range(M):
                if qr[a] > 0:
                    ff = sp.Integer(1)
                    for m in range(int(qr[a])):
                        ff *= (n_sym[a] - m)
                    prop_expr *= ff / sp.factorial(int(qr[a]))

            # Full contribution of this reaction: z_k * propensity * shift.
            term = sp.expand(prop_expr * shift_expr)

            # Extract polynomial coefficients
            # Decompose each monomial into a coefficient times a product
            # of powers of n_a, then record the exponent tuple p.
            for monomial in sp.Add.make_args(term):
                coeff = sp.Integer(1)
                p = [0] * M
                for factor in monomial.as_ordered_factors():
                    if factor.is_Pow:
                        base, exp = factor.base, factor.exp
                        if base in n_sym:
                            p[n_sym.index(base)] += int(exp)
                        else:
                            coeff *= factor
                    elif factor in n_sym:
                        p[n_sym.index(factor)] += 1
                    else:
                        coeff *= factor
                p = tuple(p)
                if coeff == 0:
                    continue
                d_c[p] = d_c.get(p, sp.Integer(0)) + z[k_idx] * coeff

        # Drop zero coefficients and simplify what remains.
        derivs[c] = {p: sp.simplify(v) for p, v in d_c.items() if v != 0}

    return derivs

def _normal_order_product(p, q, M):
    """
    Normal-order the product  prod_w a_w^{p_w} b_w^{q_w}  (with a's
    to the right of b's -- i.e., NOT yet normal-ordered) using
    Eq. (normal-order) species by species.

    Parameters
    ----------
    p : list of int
        Exponents of the raising operators (left factor).
    q : list of int
        Exponents of the lowering operators (right factor).
    M : int
        Number of species.

    Returns
    -------
    dict
        { (p', q'): coeff } of normal-ordered exponent pairs, where
        p' = a-exponents (left) and q' = b-exponents (right).
    """
    # Start with a single term corresponding to the input
    terms = {(tuple(p), tuple(q)): sp.Integer(1)}

    for omega in range(M):
        new_terms = {}
        for (pa, pb), coeff in terms.items():
            P_omega = pa[omega]
            Q_omega = pb[omega]
            if P_omega == 0 or Q_omega == 0:
                # Already normal-ordered in this species (or trivial)
                key = (pa, pb)
                new_terms[key] = new_terms.get(key, sp.Integer(0)) + coeff
                continue
            # Apply Eq. (normal-order):
            #   b^I a^C = sum_i binom(I, I-i) * C!/(C-i)! a^{C-i} b^{I-i}
            # Here I = Q_omega (b-exponent), C = P_omega (a-exponent).
            for i in range(min(P_omega, Q_omega) + 1):
                factor = (sp.binomial(Q_omega, Q_omega - i)
                          * sp.factorial(P_omega) / sp.factorial(P_omega - i))
                pa_new = list(pa); pa_new[omega] = P_omega - i
                pb_new = list(pb); pb_new[omega] = Q_omega - i
                key = (tuple(pa_new), tuple(pb_new))
                new_terms[key] = new_terms.get(key, sp.Integer(0)) + coeff * factor
        terms = new_terms

    return terms

def _set_partitions(elements):
    """Yield all set partitions of a list of labels."""
    if not elements:
        yield []
        return

    first = elements[0]
    rest = elements[1:]

    for part in _set_partitions(rest):
        # first as singleton
        yield [[first]] + part

        # first added to each existing block
        for i in range(len(part)):
            new = [block.copy() for block in part]
            new[i].append(first)
            yield new


def _expand_moment(c, moment, target_index, m_safe, M):
    """
    Expand a moment multi-index c into a sympy expression in the stored
    power moments using the chosen cumulant closure.

    For total order <= moment, return the state moment directly.

    For total order > moment, use the standard cumulant closure:
    cumulants of order greater than moment are set to zero.

    Parameters
    ----------
    c : tuple of int
        Moment multi-index.
    moment : int
        Closure order.
    target_index : dict
        Mapping from moment tuple to index in m_safe.
    m_safe : list of sympy.Symbol
        State moment symbols.
    M : int
        Number of species.
    """
    d = sum(c)

    if d <= moment:
        return m_safe[target_index[c]]

    # Flatten c into a labelled list of species positions.
    positions = [a for a, cw in enumerate(c) for _ in range(cw)]
    labels = list(range(d))
    species_of_label = positions

    def counts_to_moment(lbls):
        counts = [0] * M
        for i in lbls:
            counts[species_of_label[i]] += 1
        key = tuple(counts)
        if sum(key) > moment:
            raise RuntimeError(
                "Internal error: cumulant requested from a block larger than closure order."
            )
        return m_safe[target_index[key]]

    def block_cumulant(lbls):
        n = len(lbls)

        if n == 0:
            return sp.Integer(1)

        raw = counts_to_moment(lbls)

        if n == 1:
            return raw

        result = sp.Integer(0)

        for part in _set_partitions(lbls):
            k = len(part)

            if k == 1:
                term = raw
            else:
                term = sp.Integer(1)
                for block in part:
                    term *= counts_to_moment(block)

            result += (-1) ** (k - 1) * factorial(k - 1) * term

        return result

    def moment_expansion(lbls):
        result = sp.Integer(0)

        for part in _set_partitions(lbls):
            if any(len(block) > moment for block in part):
                continue

            term = sp.Integer(1)
            for block in part:
                term *= block_cumulant(block)

            result += term

        return result

    return moment_expansion(labels)

def _get_moment_ode_func(crn, moment=2, clip_negative=True):
    """
    Generate a NumPy function for the closed moment ODEs up to "moment".

    Parameters
    ----------
    crn : CRN
        The chemical reaction network instance.
    moment : int
        The order of the moment expansion.
    clip_negative : bool
        If True, clip the state vector to non-negative values at each
        ODE step. This prevents non-physical negative moments (which
        the cumulant closure can produce at late times) from corrupting
        the integration.

    Returns
    -------
    ode_wrapper : callable
        A function f(t, y, rate_values) -> dy/dt.
    targets : list of tuple
        The ordered list of moment tuples corresponding to the entries
        of y. Each tuple has length M.

    Notes
    -----
    The closure is chosen as follows:
    - moment == 1: mean-field closure.
    - moment >= 2: cumulant closure (3rd-order cumulants set to zero).
    """
    M = crn.M

    # Unclosed moment ODEs in integer-tuple representation
    unclosed = _build_unclosed_moment_odes(crn, moment)

    # Order the state moments by (total order, tuple) and index them
    targets = sorted(unclosed.keys(), key=lambda c: (sum(c), c))
    target_index = {c: i for i, c in enumerate(targets)}

    # Safe symbolic names for the lambdified function: m_0, m_1, ... for
    # the moments, z_0, z_1, ... for the rate constants
    m_safe = [sp.Symbol(f"m_{i}") for i in range(len(targets))]
    z_safe = [sp.Symbol(f"z{i}") for i in range(crn.s)]
    z_map = {sp.Symbol(f"z{i}"): z_safe[i] for i in range(crn.s)}

    # Build the closed RHS of each moment equation by expanding every
    # higher-order moment that appears in the unclosed RHS
    rhs_exprs = []
    for c in targets:
        rhs = sp.Integer(0)
        for c_prime, coeff in unclosed[c].items():
            coeff_safe = coeff.subs(z_map)
            rhs += coeff_safe * _expand_moment(c_prime, moment,
                                               target_index, m_safe, M)
        rhs_exprs.append(rhs)

    # Lambdify the system: dy/dt = f(m_0, ..., m_{K-1}, z_0, ..., z_{S-1})
    f = sp.lambdify(m_safe + z_safe, rhs_exprs, modules="numpy")

    def ode_wrapper(t, y, rate_values):
        # Clip non-positive moments so the closure does not produce NaNs
        # or non-physical negative values that corrupt the integration
        if clip_negative:
            y_eff = np.maximum(y, 0.0)
        else:
            y_eff = y
        return f(*list(y_eff), *list(rate_values))

    return ode_wrapper, targets