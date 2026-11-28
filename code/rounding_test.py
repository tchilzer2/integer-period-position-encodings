"""
Rounding test: does snapping a decimal tail to a reptend (k/p) grid beat ordinary rounding?

Fair comparison = same number of levels (same information, log2(levels) bits).

Run:  python rounding_test.py
Pure Python + numpy. No GPU needed.

To test YOUR OWN rule, edit custom_rule() below. It receives a tail value in [0,1) as a
float and must return the value it "rounds to". Then set USE_CUSTOM = True and say how many
levels (distinct outputs) your rule can produce in CUSTOM_LEVELS, so the comparison is fair.
"""
import math
import numpy as np

rng = np.random.default_rng(12345)
N = 200_000                     # random tails per test
USE_CUSTOM = False
CUSTOM_LEVELS = 7               # how many distinct outputs your rule can produce


def custom_rule(x: float) -> float:
    # Replace with your own solve for a tail. Default: identity (no rounding).
    return x


# ---------- helpers ----------
def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def prime_factors(n):
    f, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            f.add(d)
            n //= d
        d += 1
    if n > 1:
        f.add(n)
    return f


def is_full_reptend(p):
    return (p > 5 and is_prime(p)
            and all(pow(10, (p - 1) // q, p) != 1 for q in prime_factors(p - 1)))


def nearest_full_reptend(n):
    best = None
    for p in range(max(7, n - 200), n + 200):
        if is_full_reptend(p) and (best is None or abs(p - n) < abs(best - n)):
            best = p
    return best


# ---------- quantizers (all return values in [0,1]) ----------
def round_half_up(x, m):
    s = 10 ** m
    return np.floor(x * s + 0.5) / s


def round_half_even(x, m):          # "banker's" rounding
    s = 10 ** m
    return np.round(x * s) / s      # numpy rounds half to even


def truncate(x, m):
    s = 10 ** m
    return np.floor(x * s) / s


def snap_to_kp(x, p):
    """Nearest k/p, k = 0..p  (the 'reptend grid')."""
    return np.round(x * p) / p


def uniform_levels(x, levels):
    """Ideal uniform quantizer with `levels` evenly spaced points on [0,1]."""
    return np.round(x * (levels - 1)) / (levels - 1)


def report(name, q, x):
    err = q - x
    return (f"{name:<36s}"
            f" mean|err|={np.mean(np.abs(err)):.3e}  max|err|={np.max(np.abs(err)):.3e}"
            f"  mean signed err={np.mean(err):+.2e}")


def main():
    x = rng.random(N)               # random "tails" in [0,1)
    print(f"{N:,} random tails in [0,1)\n")

    print("=== A. Equal-information comparison (same number of levels) ===")
    for m in (1, 2, 3, 4):
        levels = 10 ** m + 1        # round-to-m-digits has 10^m + 1 reachable points on [0,1]
        p = nearest_full_reptend(10 ** m)
        print(f"\n-- keep {m} decimal digit(s): ~{levels} levels (~{math.log2(levels):.2f} bits) --")
        print(report(f"decimal, half-up ({m} digits)", round_half_up(x, m), x))
        print(report(f"decimal, half-even ({m} digits)", round_half_even(x, m), x))
        print(report(f"decimal, truncate ({m} digits)", truncate(x, m), x))
        print(report(f"reptend grid k/{p} ({p+1} levels)", snap_to_kp(x, p), x))
        print(report(f"ideal uniform, {p+1} levels", uniform_levels(x, p + 1), x))

    print("\n=== B. The specific proposal: use 1/7 for a tail of up to 6 digits ===")
    q7 = snap_to_kp(x, 7)
    print(report("snap to k/7 (8 levels, 3 bits)", q7, x))
    print(report("keep 6 digits (1e6 levels, ~20 bits)", round_half_up(x, 6), x))
    six_digit = np.floor(x * 10**6).astype(np.int64)
    k7 = {round(k / 7 * 10**6) for k in range(0, 8)}
    exact = np.isin(six_digit, list(k7)).mean()
    print(f"Fraction of random 6-digit tails that are EXACTLY a k/7 pattern: {exact:.2e}"
          f"  (only {len(k7)} of 1,000,000 possible tails)")

    print("\n=== C. Information floor ===")
    print("A random L-digit tail has 10^L possibilities = L*log2(10) bits. Any scheme that "
          "returns it EXACTLY must keep that many bits (counting argument). A scheme with fewer "
          "bits is lossy by definition: it is rounding to a coarser grid.")

    if USE_CUSTOM:
        print("\n=== D. YOUR RULE ===")
        qc = np.array([custom_rule(float(v)) for v in x[:20000]])
        xs = x[:20000]
        print(report(f"custom rule ({CUSTOM_LEVELS} levels)", qc, xs))
        print(report(f"ideal uniform, {CUSTOM_LEVELS} levels", uniform_levels(xs, CUSTOM_LEVELS), xs))
        print("If your rule's error is not clearly below the ideal-uniform line at the same level "
              "count, it is not more accurate than ordinary quantization.")


if __name__ == "__main__":
    main()
