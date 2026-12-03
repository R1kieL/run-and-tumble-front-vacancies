"""Reproduce finite-size laws, trajectory checks, and the manuscript figure.

Time and length are measured in units of the inverse reversal rate and the
persistence length. Run with Python 3.12 and the accompanying requirements.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from scipy import integrate, optimize, special, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NODES, WEIGHTS = special.roots_legendre(56)
ROOT = Path(__file__).resolve().parent


def edge_mass(age, width):
    """One-particle probability in the closed strip [age-width, age]."""
    if width < 0 or age < 0:
        raise ValueError("Age and strip width must be nonnegative")
    if width >= 2 * age:
        return 1.0
    atom = 0.5 * np.exp(-age)
    if width == 0:
        return atom
    if width > age:
        return 1.0 - edge_mass(age, 2 * age - width)
    if width == age:
        return 0.5
    u = 0.5 * width * (NODES + 1)
    z = np.sqrt(u * (2 * age - u))
    # z-age = -(age-u)^2/(age+z), also accurate far from the front.
    damping = np.exp(-((age - u) / (age + z)) * (age - u))
    density = damping * (special.i0e(z) + age * special.i1e(z) / z) / 2
    return atom + 0.5 * width * np.dot(WEIGHTS, density)


def switch_count_mass(age, width):
    """Independent calculation via Poisson flip counts and Dirichlet spacings."""
    if width >= 2 * age:
        return 1.0
    fraction = width / (2 * age)
    k = np.arange(1, int(stats.poisson.isf(1e-15, age)) + 2)
    left = (k + 1) // 2
    right = k + 1 - left
    one_sign = special.betainc(left, right, fraction)
    other_sign = special.betainc(right, left, fraction)
    return (np.exp(-age) + np.dot(stats.poisson.pmf(k, age), one_sign + other_sign)) / 2


def adaptive_edge_mass(age, width):
    """Check rare strips using the Bessel argument as the integration variable."""
    endpoint = np.sqrt(width * (2 * age - width))

    def density(z):
        numerator = z * special.i0e(z) + age * special.i1e(z)
        return np.exp(z - endpoint) * numerator / np.sqrt((age - z) * (age + z))

    integral = integrate.quad(density, 0, endpoint, epsabs=1e-14, epsrel=2e-12)[0]
    return 0.5 * np.exp(endpoint - age) * (np.exp(-endpoint) + integral)


def log_void(age, n, right, left=None):
    """Log probability that all N particles avoid the specified edge strips."""
    if left is not None and right + left >= 2 * age:
        return -np.inf
    mass = edge_mass(age, right)
    if left is not None:
        mass += edge_mass(age, left)
    if mass >= 1:
        return -np.inf
    return float(n) * np.log1p(-mass)


def poisson_integral(n, rho, right, left=None):
    """Poisson-clock void probability divided by rho * (2/N)^rho."""
    level = np.log(float(n) / 2)

    def kernel(offset):
        return np.exp(-rho * offset + log_void(level + offset, n, right, left))

    early = integrate.quad(kernel, -level, 0, epsabs=2e-12, epsrel=2e-10)[0]
    late = integrate.quad(kernel, 0, np.inf, epsabs=2e-12, epsrel=2e-10)[0]
    return early + late


def lomax_probability(n, beta, right, left=None):
    """Void probability for stationary age survival (1+a)^(-beta)."""
    level = np.log(float(n) / 2)
    # The survival function of a continuous age evaluated at itself is uniform.
    def kernel(uniform):
        age = np.expm1(-np.log(uniform) / beta)
        return np.exp(log_void(age, n, right, left))

    cuts = [(1 + level) ** (-beta)]
    boundary = right / 2 if left is None else (right + left) / 2
    if boundary > 0:
        cuts.append((1 + boundary) ** (-beta))
    return integrate.quad(kernel, 0, 1, points=sorted(set(cuts)),
                          epsabs=2e-12, epsrel=2e-9, limit=130)[0]


def weibull_scales(level, delta):
    """Mean-one inter-reset intervals and the local scale of the elapsed age."""
    scale = 1 / special.gamma(1 + 1 / delta)
    age_excess = scale**delta * level**(1 - delta) / delta
    return scale, age_excess


def weibull_integral(n, delta, right, left=None):
    """Void probability divided by b_L * exp[-(L/scale)^delta] (mean S = 1)."""
    level = np.log(float(n) / 2)
    scale, age_excess = weibull_scales(level, delta)
    power_at_level = (level / scale)**delta

    def kernel(offset):
        age = level + age_excess * offset
        weight = power_at_level - (age / scale)**delta
        return np.exp(weight + log_void(age, n, right, left))

    early = integrate.quad(kernel, -level / age_excess, 0,
                           epsabs=3e-11, epsrel=2e-9)[0]
    late = integrate.quad(kernel, 0, np.inf, epsabs=3e-11, epsrel=2e-9, limit=130)[0]
    return early + late


def weibull_vacancy_via_lifetime(n, delta):
    """Average age survival over the last right-moving component's lifetime."""
    level = np.log(float(n) / 2)
    scale, _ = weibull_scales(level, delta)
    age_tail_at_level = special.gammaincc(1 / delta, (level / scale)**delta)

    def kernel(uniform):
        tail_at_lifetime = -np.expm1(np.log(uniform) / float(n))
        lifetime = max(0., -np.log(2 * tail_at_lifetime))
        tail = special.gammaincc(1 / delta, (lifetime / scale)**delta)
        return tail / age_tail_at_level

    return age_tail_at_level * integrate.quad(kernel, 0, 1, epsrel=2e-10)[0]


def vacancy_exact(n, rho, both=False):
    """Finite-N Poisson-clock vacancy probability from the beta integral."""
    value = rho * np.exp(special.betaln(rho, n + 1.0))
    if both:
        return value
    return 2**rho * value * special.betainc(rho, n + 1.0, 0.5)


@lru_cache(maxsize=None)
def normalization(n, exponent, clock):
    if clock == "Poisson":
        return poisson_integral(n, exponent, 0)
    if clock == "Weibull":
        return weibull_integral(n, exponent, 0)
    return lomax_probability(n, exponent, 0)


def finite_survival(n, exponent, x, clock):
    """Condition on a vacant right front; x uses that clock's gap scaling."""
    level = np.log(float(n) / 2)
    if clock == "Poisson":
        value = poisson_integral(n, exponent, x / level)
    elif clock == "Weibull":
        _, age_excess = weibull_scales(level, exponent)
        value = weibull_integral(n, exponent, x * age_excess**2 / level)
    else:
        value = lomax_probability(n, exponent, x * level)
    return value / normalization(n, exponent, clock)


def poisson_limit(y, rho):
    return special.i0(np.sqrt(2 * y)) ** (-rho)


def poisson_corrected(n, y, rho):
    level = np.log(float(n) / 2)
    z = np.sqrt(2 * y)
    h = special.i0(z)
    y_hprime = z * special.i1(z) / 2
    correction = rho * y_hprime * (2 - special.digamma(rho + 1) + np.log(h)) / h
    return h ** (-rho) * (1 - correction / level)


def heavy_limit(x, beta):
    return (1 + x + np.sqrt(2 * x)) ** (-beta)


@dataclass
class Sample:
    right: np.ndarray
    left: np.ndarray


def sample_gases(n, repetitions, exponent, clock, seed):
    """Sample exact snapshot positions, independently of the propagator.

    Conditional on k flips, the k+1 intervals are uniform simplex spacings.
    The total time travelling left is beta distributed for k>=1. At k=0
    the initial sign puts the walker exactly on one of the fronts.
    """
    rng = np.random.default_rng(seed)
    if clock == "Poisson":
        ages = rng.exponential(1 / exponent, repetitions)
    elif clock == "Weibull":
        scale, _ = weibull_scales(1, exponent)
        ages = scale * rng.gamma(1 / exponent, size=repetitions)**(1 / exponent)
    else:
        ages = rng.pareto(exponent, repetitions)
    right_gap = np.empty(repetitions)
    left_gap = np.empty(repetitions)
    for start in range(0, repetitions, 600):
        stop = min(start + 600, repetitions)
        age = ages[start:stop, None]
        shape = (stop - start, n)
        flips = rng.poisson(age, size=shape)
        starts_left = rng.integers(0, 2, size=shape)
        left_runs = (flips + 1 + starts_left) // 2
        right_runs = flips + 1 - left_runs
        # Keep both gaps accurate even if a walker is very close to the left edge.
        time_left = starts_left.astype(float)
        time_right = 1.0 - time_left
        moved = flips > 0
        g_left = rng.gamma(left_runs[moved])
        g_right = rng.gamma(right_runs[moved])
        total = g_left + g_right
        time_left[moved] = g_left / total
        time_right[moved] = g_right / total
        right_gap[start:stop] = 2 * age[:, 0] * np.min(time_left, axis=1)
        left_gap[start:stop] = 2 * age[:, 0] * np.min(time_right, axis=1)
    return Sample(right_gap, left_gap)


def check_binomial(label, indicators, expected):
    observed = np.mean(indicators)
    stderr = np.sqrt(expected * (1 - expected) / len(indicators))
    z = (observed - expected) / stderr
    print(f"  {label:24}  {expected:.7f}  {observed:.7f}  {z:+.2f}")
    assert abs(z) < 5, (label, expected, observed, stderr)


def check_calculations():
    errors = []
    for age in (0.15, 0.8, 3, 12, 20):
        for fraction in (0, 0.001, 0.08, 0.41, 0.5, 0.82, 0.999, 1):
            width = 2 * age * fraction
            errors.append(abs(edge_mass(age, width) - switch_count_mass(age, width)))
    print(f"Switch-count mixture versus propagator: max absolute error {max(errors):.3g}")
    assert max(errors) < 3e-13
    for age in (17., 125., 650.):
        for width in (0.01, 0.5, 4., age / 4):
            assert np.isclose(edge_mass(age, width), adaptive_edge_mass(age, width),
                              rtol=2e-11, atol=0)
    print("Rare strips: 12 relative-accuracy comparisons in two integration variables passed.")
    for n in (3, 19, 100, 100_000):
        for rho in (0.4, 1.0, 2.3):
            factor = rho * (2 / n) ** rho
            for both in (True, False):
                direct = factor * poisson_integral(n, rho, 0, 0 if both else None)
                assert np.isclose(direct, vacancy_exact(n, rho, both), rtol=2e-9, atol=0)
    print("One- and two-front beta identities: 24 quadrature comparisons passed.")
    for rho in (0.5, 1, 2):
        y, z = 0.7, 1.6
        predicted = (special.i0(np.sqrt(2*y)) + special.i0(np.sqrt(2*z))) ** (-rho)
        discrepancies = []
        for n in (10**6, 10**60):
            level = np.log(float(n) / 2)
            joint = poisson_integral(n, rho, y/level, z/level)
            discrepancies.append(abs(joint / normalization(n, rho, "Poisson") - predicted))
        assert discrepancies[1] < discrepancies[0]
    print("Joint nonzero strip widths: three Poisson rate ratios checked.")
    print("Conditional Poisson strip survival, rho=1, y=2")
    print("     N           exact     leading  first correction")
    for n in (100, 10**6, 10**24, 10**60):
        exact = finite_survival(n, 1.0, 2, "Poisson")
        leading = poisson_limit(2, 1)
        corrected = poisson_corrected(n, 2, 1)
        print(f"  {n:.0e}      {exact:.8f}  {leading:.8f}  {corrected:.8f}")
    for rho in (0.5, 1, 2):
        for y in (0.5, 2, 4):
            # Check the independently derived coefficient by Richardson extrapolation.
            levels = np.array([50., 100., 200.])
            leading = poisson_limit(y, rho)
            sizes = [int(2 * np.exp(level)) for level in levels]
            slope = [level * (finite_survival(n, rho, y, "Poisson") - leading)
                     for level, n in zip(levels, sizes)]
            extrapolated = (slope[0] - 6*slope[1] + 8*slope[2]) / 3
            predicted = levels[-1] * (poisson_corrected(sizes[-1], y, rho) - leading)
            assert np.isclose(extrapolated, predicted, rtol=0.0015, atol=1e-5)
    print("First logarithmic correction: nine extrapolated coefficients passed.")
    print("Conditional heavy-tail survival, beta=1, x=0.5")
    for n in (100, 10**6, 10**24, 10**60):
        exact = finite_survival(n, 1, 0.5, "Lomax")
        print(f"  {n:.0e}      {exact:.8f}  (limit {heavy_limit(0.5, 1):.8f})")
    for beta in (0.7, 1., 2.):
        for x in (0.1, 0.5, 2.):
            limit = heavy_limit(x, beta)
            first = finite_survival(10**6, beta, x, "Lomax")
            last = finite_survival(10**60, beta, x, "Lomax")
            assert abs(last - limit) < abs(first - limit)
    print("Heavy-tail scaling: nine parameter pairs approached their predicted limits.")
    print("Weibull clocks, conditional scaled-gap survival at x=0.5 (limit exp(-1))")
    for delta in (1/3, 0.5, 2/3):
        values = [finite_survival(n, delta, 0.5, "Weibull")
                  for n in (100, 10**6, 10**24, 10**60, 10**240)]
        print(f"  delta={delta:.6f}    " + "  ".join(f"{v:.7f}" for v in values))
        assert abs(values[-1]-np.exp(-1)) < abs(values[0]-np.exp(-1))
        for n in (100, 10**6, 10**24, 10**240):
            level = np.log(float(n) / 2)
            scale, age_excess = weibull_scales(level, delta)
            from_age = age_excess * np.exp(-(level / scale)**delta) * normalization(n, delta, "Weibull")
            assert np.isclose(from_age, weibull_vacancy_via_lifetime(n, delta), rtol=1e-8, atol=0)
    print("Weibull vacancies: 12 age and parallel-lifetime integrations agree.")
    median = optimize.brentq(lambda y: poisson_limit(y, 1) - 0.5, 0, 10)
    print(f"Limiting median constants (matched clocks): {median:.8f}, {2-np.sqrt(3):.8f}.")


def check_samples():
    n, repetitions = 100, 120_000
    level = np.log(n / 2)
    result = {}
    for clock, exponent, seed in (("Poisson", 1., 78321), ("Lomax", 1., 93172),
                                  ("Weibull", 0.5, 27961)):
        sample = sample_gases(n, repetitions, exponent, clock, seed)
        vacant = sample.right > 0
        both = vacant & (sample.left > 0)
        if clock == "Poisson":
            p0 = vacancy_exact(n, 1)
            p2 = vacancy_exact(n, 1, both=True)
            scaled = level * sample.right[vacant]
            abscissae = (0.5, 1., 2., 3.5)
        elif clock == "Lomax":
            p0 = lomax_probability(n, 1, 0)
            p2 = lomax_probability(n, 1, 0, 0)
            scaled = sample.right[vacant] / level
            abscissae = (0.1, 0.4, 1., 2.)
        else:
            scale, age_excess = weibull_scales(level, exponent)
            prefactor = age_excess * np.exp(-(level / scale)**exponent)
            p0 = prefactor * normalization(n, exponent, clock)
            p2 = prefactor * weibull_integral(n, exponent, 0, 0)
            scaled = sample.right[vacant] * level / age_excess**2
            abscissae = (0.2, 0.5, 1., 2.)
        print(f"{clock}, {repetitions} gases of {n}; {sum(vacant)} right vacancies")
        print("  event                       exact   simulation  z-score")
        check_binomial("right vacant", vacant, p0)
        check_binomial("both vacant", both, p2)
        if clock == "Poisson":
            d, e = 0.7 / level, 1.6 / level
            p_joint = (2 / n) * poisson_integral(n, 1, d, e)
        elif clock == "Lomax":
            d, e = 0.2 * level, 0.4 * level
            p_joint = lomax_probability(n, 1, d, e)
        else:
            d, e = 0.2 * age_excess**2 / level, 0.4 * age_excess**2 / level
            p_joint = prefactor * weibull_integral(n, exponent, d, e)
        check_binomial("two empty strips", (sample.right > d) & (sample.left > e), p_joint)
        for x in abscissae:
            check_binomial(f"conditional gap > {x}", scaled > x,
                           finite_survival(n, exponent, x, clock))
        result[clock] = (scaled, abscissae)
    return result


def make_figure(samples):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True, layout="constrained")
    colors = ("#ad4b24", "#2a8077", "#416fa8")
    sizes = (100, 10**6, 10**24)
    for ax, clock, panel, end in zip(axes, ("Poisson", "Lomax"), ("a", "b"), (5., 2.5)):
        xs = np.linspace(0, end, 56)
        for n, color, label in zip(sizes, colors, (r"$10^2$", r"$10^6$", r"$10^{24}$")):
            ax.plot(xs, [finite_survival(n, 1, x, clock) for x in xs],
                    lw=1.55, color=color, label=f"$N=$ {label}")
        curve = poisson_limit(xs, 1) if clock == "Poisson" else heavy_limit(xs, 1)
        ax.plot(xs, curve, "--", color="#222b38", lw=1.5, label=r"$N\to\infty$")
        scaled, coordinates = samples[clock]
        probs = np.array([np.mean(scaled > x) for x in coordinates])
        margins = 1.96 * np.sqrt(probs * (1 - probs) / len(scaled))
        ax.errorbar(coordinates, probs, yerr=margins, fmt="o", color=colors[0],
                    mfc="white", mec=colors[0], markersize=4, capsize=2, lw=1, zorder=5)
        title = "Poisson resets" if clock == "Poisson" else "Power-law reset ages"
        ax.set_title(f"({panel})  {title}", loc="left", fontweight="bold", fontsize=10)
        ax.set(xlim=(0, end), ylim=(0, 1.02))
        ax.set_xlabel(r"Scaled gap  $L D_+$" if clock == "Poisson" else r"Scaled gap  $D_+/L$")
        ax.grid(axis="y", color="#dce1e3", lw=0.55)
    axes[0].set_ylabel("Conditional survival probability")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.8)
    destination = ROOT / "paper" / "figures" / "front_laws.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Figure written to {destination.relative_to(ROOT)}")


def weibull_medians():
    """Physical medians in persistence-length units for three matched-mean clocks."""
    sizes = [10**k for k in (2, 4, 8, 16, 32, 60, 100, 160, 240)]
    levels = np.log(np.array(sizes, dtype=float) / 2)
    fig, ax = plt.subplots(figsize=(5.5, 2.45), layout="constrained")
    for delta, color, label in ((1/3, "#ad4b24", "1/3"), (0.5, "#2a8077", "1/2"),
                                (2/3, "#416fa8", "2/3")):
        _, age_excess = weibull_scales(levels, delta)
        scale = age_excess**2 / levels
        medians = []
        for n, multiplier in zip(sizes, scale):
            func = lambda x: finite_survival(n, delta, x, "Weibull") - 0.5
            medians.append(multiplier * optimize.brentq(func, 0, 12, xtol=1e-10))
        ax.loglog(levels, medians, "o-", color=color, ms=3, lw=1.3, label=rf"$\delta={label}$")
        ax.loglog(levels, (np.log(2)**2 / 2) * scale, "--", color=color, lw=1.1)
        print(f"  delta={label}   unscaled medians at N=100,10^240: "
              f"{medians[0]:.7f}, {medians[-1]:.7f}")
    ax.set(xlabel=r"Logarithmic size  $L=\log(N/2)$",
           ylabel=r"Conditional median of $D_+$")
    ax.grid(which="major", axis="both", color="#dce1e3", lw=0.5)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=8, handlelength=1.3)
    destination = ROOT / "paper" / "figures" / "weibull_medians.pdf"
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Figure written to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="also rebuild the PDF figure")
    args = parser.parse_args()
    check_calculations()
    samples = check_samples()
    if args.figure:
        make_figure(samples)
        weibull_medians()
