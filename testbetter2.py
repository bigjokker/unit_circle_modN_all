#!/usr/bin/env python3
# unit_circle_modN_all.py
# Sample or verify solutions to x^2 + A*y^2 ≡ B (mod N).
# Modes:
#   param    -> fast rational parametrization (B=1; may reveal a factor)
#   prime    -> search T=4kN+B (B odd, or B=2 special) prime-like + Cornacchia
#               (sieve + optional multiprocessing, multi-solution)
#   verify   -> hardened checker with provenance, t-recovery and gcd sniffs
#   compose  -> group law: compose one or more solutions (x,y) under Z[sqrt(-A)] mod N
#   crt      -> solve modulo factored N: ∏ p_i^e_i, with odd p_i Hensel lift; p=2 via 2-adic stepping
#   batch    -> run param/prime across a list/range of A values; parallel across A if desired
#   hybrid   -> try param quickly; if no hit/factor, fall back to prime
#   selftest -> quick built-in smoke tests
#
# Python 3.8+

import argparse, random, json, sys, hashlib, csv, os
from math import isqrt, gcd
from typing import Optional, Tuple, List, Dict, Iterable
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import islice

# A well-known 2048-bit RSA modulus
RSA_2048_N = 2519590847565789349402718324004839857142928212620403202777713783604366202070759555626401852588078440691829064124951508218929855914917618450280848912007284499268739280728777673597141834727026189637501497182469116507761337985909570009733045974880842840179742910064245869181719511874612151517265463228221686998754918242243363725908514186546204357679842338718477449442074022384966807237540068014837888908838532623612836537824281198163815010674810451660377306056201619676256133844143603833904414952634432190114657544454178424020924616515723350778707749817125772467962926386356373289912154831438167899885040445364023527381951378636564391212010397122822120720357

# ---------- tiny logging with caps ----------
def _mk_logger(verbose: int = 0, cap: int = 200):
    count = {"n": 0}
    def log(*args, **kwargs):
        if verbose <= 0:
            return
        if verbose == 1:
            # summary-level only: ignore per-item
            return
        # verbose >=2: per-item, but cap to avoid floods
        if count["n"] < cap or verbose >= 3:
            print(*args, file=sys.stderr, **{k:v for k,v in kwargs.items() if k!="file"})
        count["n"] += 1
    def summary(*args, **kwargs):
        if verbose >= 1:
            print(*args, file=sys.stderr, **{k:v for k,v in kwargs.items() if k!="file"})
    return log, summary

# ---------- deterministic RNG ----------
_SMALL_PRIMES = [2,3,5,7,11,13,17,19,23,29,31]
def _rng_for_n(seed: int, n: int) -> random.Random:
    """Deterministic RNG per (seed, n) using blake2b; stable across processes/runs."""
    if seed is None:
        return random
    b = f"{seed}:{n}".encode()
    h = hashlib.blake2b(b, digest_size=16).digest()
    return random.Random(int.from_bytes(h, "big"))

# ---------- Miller–Rabin ----------
def _mr_witness(a: int, n: int, d: int, s: int) -> bool:
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return False
    for _ in range(s - 1):
        x = (x * x) % n
        if x == n - 1:
            return False
    return True  # composite

def _mr_deterministic_64(n: int) -> bool:
    """Deterministic for n < 2^64 using known bases."""
    if n < 2: return False
    # small prime check
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    # n-1 = d*2^s
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # Known good basis set for < 2^64
    for a in (2, 3, 5, 7, 11, 13, 17):
        if a % n == 0:
            return True
        if _mr_witness(a, n, d, s):
            return False
    return True

def miller_rabin(n: int, rounds: int = 40, seed: int = None) -> bool:
    if n < 2: return False
    # quick small primes
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    # fast deterministic path for 64-bit
    if n < (1 << 64):
        return _mr_deterministic_64(n)
    # write n-1 = d*2^s
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = _rng_for_n(seed, n)
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        if _mr_witness(a, n, d, s):
            return False
    return True

# ---------- symbols (cached) ----------
@lru_cache(maxsize=200_000)
def jacobi(a: int, n: int) -> int:
    """Jacobi symbol (a|n) for odd n>0. Returns -1, 0, or 1."""
    if n <= 0 or n % 2 == 0: raise ValueError("n must be a positive odd integer.")
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5): result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3: result = -result
        a %= n
    return result if n == 1 else 0

@lru_cache(maxsize=200_000)
def legendre(a: int, p: int) -> int:
    """Legendre symbol (a|p), with p an odd prime."""
    a %= p
    if a == 0: return 0
    t = pow(a, (p - 1) // 2, p)
    return -1 if t == p - 1 else t  # 0,1,-1

# ---------- Tonelli–Shanks & Cornacchia ----------
def tonelli_shanks(n: int, p: int) -> Optional[int]:
    """Find r with r^2 ≡ n (mod p) for odd prime p; None if n non-residue."""
    n %= p
    if n == 0: return 0
    if p == 2: return n
    if legendre(n, p) != 1: return None
    # p-1 = q * 2^s with q odd
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    # find z non-residue
    z = 2
    while legendre(z, p) != -1:
        z += 1
    c = pow(z, q, p)
    x = pow(n, (q + 1) // 2, p)
    t = pow(n, q, p)
    m = s
    while t != 1:
        i = 1
        t2i = pow(t, 2, p)
        while i < m and t2i != 1:
            t2i = pow(t2i, 2, p)
            i += 1
        if t2i != 1:
            return None  # defensive
        b = pow(c, 1 << (m - i - 1), p)
        x = (x * b) % p
        c = (b * b) % p
        t = (t * c) % p
        m = i
    return x

def _is_square(n: int) -> bool:
    if n < 0: return False
    r = isqrt(n)
    return r*r == n

def cornacchia(p: int, A: int = 1) -> Optional[Tuple[int,int]]:
    """
    Return (x,y) with x^2 + A*y^2 = p, or None.
    Requires p prime, gcd(A,p)=1, and (-A|p)=1. Tries both square roots of -A.
    """
    assert p > 2 and p % 2 == 1
    if A <= 0: return None
    if legendre((-A) % p, p) != 1: return None
    def try_root(s):
        a, b = p, s
        while b*b > p:
            a, b = b, a % b
        x = b
        t = p - x*x
        if t % A != 0: return None
        y2 = t // A
        if not _is_square(y2): return None
        return x, isqrt(y2)
    s = tonelli_shanks((-A) % p, p)
    if s is None: return None
    sol = try_root(s)
    if sol is not None: return sol
    return try_root((p - s) % p)

# ---------- inverses ----------
def inv_mod(a, n):
    try:
        return pow(a, -1, n)  # 3.8+
    except ValueError:
        return None

# ---------- small helpers ----------
def _small_trial_divides(T: int, primes=(3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71)):
    for p in primes:
        if T == p:
            return False
        if T % p == 0:
            return True
    return False

def _adaptive_sieve_bound(N: int, k_limit: int, user_bound: int = None) -> int:
    if user_bound and user_bound > 0:
        return user_bound
    try:
        rough = int((4 * max(1, k_limit) * max(3, N)) ** 0.5)
    except Exception:
        rough = 10000
    return max(10_000, min(100_000, rough + 1024))

# ---------- Fast parametric sampler (B=1 only) ----------
def parametric_unit_multi(N: int, A: int = 1, num_solutions: int = 1, max_tries: int = 1000,
                          seed: int = None, unique_only: bool = True, verbose: int = 0):
    """
    Return dict with up to K solutions via rational parametrization:
       x = (1 - A t^2) / (1 + A t^2),  y = 2t / (1 + A t^2)  (mod N)
    If gcd(1 + A t^2, N) reveals a factor g, record it.
    Requires gcd(A,N)=1, N odd, B=1.
    """
    if N <= 1 or N % 2 == 0: raise ValueError("N must be an odd integer >= 3.")
    if A <= 0: raise ValueError("A must be positive.")
    if gcd(A, N) != 1: raise ValueError("Require gcd(A, N) = 1 for the parametrization.")
    log, summary = _mk_logger(verbose)
    rng = _rng_for_n(seed, N)
    sols = []
    factors = set()
    seen = set()
    tries = 0
    limit = max_tries * max(1, num_solutions)
    while tries < limit and (len(sols) < num_solutions):
        t = rng.randrange(0, N)
        d = (1 + (A * (t * t % N)) % N) % N  # 1 + A t^2 mod N
        g = gcd(d, N)
        tries += 1
        if 1 < g < N:
            log(f"[param] revealed factor g={g} via d=1+At^2, t={t}")
            factors.add(int(g))
        invd = inv_mod(d, N)
        if invd is None:
            continue
        x = ((1 - (A * (t * t % N)) % N) * invd) % N
        y = ((2 * t) * invd) % N
        # sanity (debug)
        if __debug__:
            assert (pow(x,2,N) + (A * pow(y,2,N)) % N) % N == 1 % N, "parametric sample failed verification"
        key = (x, y)
        if unique_only and key in seen:
            continue
        seen.add(key)
        sols.append({"method": "param", "x": x, "y": y, "t": t})
        log(f"[param] hit #{len(sols)}: t={t} -> (x,y)=({x},{y})")
    out = {
        "method": "param-multi",
        "N": N,
        "A": A,
        "B": 1,
        "num_requested": num_solutions,
        "num_found": len(sols),
        "tries": tries,
        "solutions": sols,
    }
    if factors:
        out["revealed_factors"] = sorted(factors)
    return out

# ---------- sieve classes for general B ----------
def _prep_skip_classes_general(N: int, B: int, bound=10000):
    """Precompute residues of k to skip when 4kN+B ≡ 0 (mod r) for odd primes r<=bound."""
    base = 4 * N
    sieve = [True] * (bound + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(bound**0.5) + 1):
        if sieve[i]:
            for j in range(i*i, bound + 1, i):
                sieve[j] = False
    ps = [p for p in range(3, bound + 1, 2) if sieve[p]]
    skips = []
    for r in ps:
        bm = base % r
        Bb = B % r
        if bm == 0:
            # if r | 4N, then T ≡ B (mod r). Only skip when B≡0 mod r, i.e. all T ≡ 0 (mod r).
            if Bb == 0:
                skips.append((r, 0, True))  # always-zero mod r unless T==r
            continue
        inv = inv_mod(bm, r)
        if inv is None:
            continue
        # 4kN + B ≡ 0 (mod r)  =>  k ≡ -B * (4N)^{-1} (mod r)
        k0 = (-(Bb * inv) % r)
        skips.append((r, k0, False))
    return skips

def _should_skip_k_for_T(k: int, T: int, skips) -> bool:
    for r, k0, always in skips:
        if always:
            if T != r and T % r == 0:
                return True
        else:
            if k % r == k0 and T != r:
                return True
    return False

# ---------- Prime-route search (multi, single-process) ----------
def _prime_route_iter(N: int, A: int, B: int, k_start: int, k_limit: int,
                      sieve_bound: int, seed: int, mr_rounds: int, verbose: int,
                      want: int) -> Iterable[Dict]:
    if N <= 1 or N % 2 == 0: raise ValueError("N must be an odd integer >= 3.")
    if A <= 0: raise ValueError("A must be positive (prefer squarefree).")
    if B % 2 == 0 and B != 2:
        raise ValueError("For prime route, use odd B (or B=2 special-case).")
    log, summary = _mk_logger(verbose)
    sieve_bound = _adaptive_sieve_bound(N, k_limit, sieve_bound)
    skips = _prep_skip_classes_general(N, B, bound=sieve_bound)
    summary(f"[prime] N={N}, A={A}, B={B}, k∈[{k_start},{k_limit}], sieve_bound={sieve_bound}, want={want}")

    # Special-case even B=2 and A=1: T=2 at k=0
    if B == 2 and A == 1 and k_start <= 0 <= k_limit:
        yield {
            "method": "prime",
            "x_mod_N": 1 % N,
            "y_mod_N": 1 % N,
            "k": 0,
            "T": 2,
            "T_probable_prime": True,
            "x": 1,
            "y": 1,
            "note": "Even-B special case: T=2"
        }

    hits = 0
    for k in range(max(1, k_start), k_limit + 1):
        T = 4 * k * N + B
        if _should_skip_k_for_T(k, T, skips):
            log(f"[prime] skip k={k} (T={T}) by residue")
            continue
        if _small_trial_divides(T):
            log(f"[prime] trial-divisible T={T}")
            continue
        if not miller_rabin(T, rounds=mr_rounds, seed=seed):
            log(f"[prime] MR composite T={T}")
            continue
        # optional Jacobi filter for A!=1
        if A != 1 and jacobi((-A) % T, T) != 1:
            log(f"[prime] Jacobi rejects T={T}")
            continue
        sol = cornacchia(T, A)
        if sol is None:
            log(f"[prime] cornacchia none for T={T}")
            continue
        x0, y0 = sol
        if __debug__:
            assert x0*x0 + A*y0*y0 == T, "Cornacchia failed identity check"
        out = {
            "method": "prime",
            "x_mod_N": x0 % N,
            "y_mod_N": y0 % N,
            "k": k,
            "T": T,
            "T_probable_prime": True,
            "x": x0,
            "y": y0,
            "sieve_bound": sieve_bound,
            "mr_rounds": mr_rounds,
            "k_start": k_start,
            "k_limit": k_limit,
            "seed": seed,
        }
        yield out
        hits += 1
        if hits >= want:
            return

def find_xy_mod_N_prime_multi(N: int, A: int = 1, B: int = 1, num_solutions: int = 1,
                              k_start: int = 1, k_limit: int = 1_000_000, sieve_bound: int = None,
                              seed: int = None, mr_rounds: int = 40, verbose: int = 0):
    want = max(1, num_solutions)
    sols = []
    for res in _prime_route_iter(N, A, B, k_start, k_limit, sieve_bound, seed, mr_rounds, verbose, want):
        sols.append(res)
        if len(sols) >= want:
            break
    return {
        "method": "prime-multi",
        "N": N, "A": A, "B": B,
        "num_requested": want,
        "num_found": len(sols),
        "solutions": sols,
    }

# ---------- Prime-route search (multiprocessing, multi hit) ----------
def _scan_chunk_multi(args):
    N, A, B, k_lo, k_hi, skips, seed, mr_rounds, want, verbose = args
    res = []
    for k in range(k_lo, k_hi):
        if k <= 0:
            continue
        T = 4 * k * N + B
        if _should_skip_k_for_T(k, T, skips):
            continue
        if _small_trial_divides(T):
            continue
        if not miller_rabin(T, rounds=mr_rounds, seed=seed):
            continue
        if A != 1 and jacobi((-A) % T, T) != 1:
            continue
        sol = cornacchia(T, A)
        if sol is not None:
            x0, y0 = sol
            if __debug__:
                assert x0*x0 + A*y0*y0 == T
            res.append((k, T, x0, y0))
            if len(res) >= want:
                break
    return res

def find_xy_mod_N_prime_parallel_multi(N: int, A: int = 1, B: int = 1, num_solutions: int = 1,
                                       k_start: int = 1, k_limit: int = 1_000_000, jobs: int = 4, chunk: int = 50_000,
                                       sieve_bound: int = None, seed: int = None, mr_rounds: int = 40, verbose: int = 0):
    if N <= 1 or N % 2 == 0: raise ValueError("N must be an odd integer >= 3.")
    if A <= 0: raise ValueError("A must be positive (prefer squarefree).")
    if B % 2 == 0 and B != 2:
        raise ValueError("For prime route, use odd B (or B=2 special-case).")
    want = max(1, num_solutions)
    sieve_bound = _adaptive_sieve_bound(N, k_limit, sieve_bound)
    skips = _prep_skip_classes_general(N, B, bound=sieve_bound)
    _, summary = _mk_logger(verbose)
    summary(f"[prime-par] N={N}, A={A}, B={B}, k∈[{k_start},{k_limit}], jobs={jobs}, chunk={chunk}, sieve_bound={sieve_bound}, want={want}")

    pres = []
    if B == 2 and A == 1 and k_start <= 0 <= k_limit:
        pres.append((0, 2, 1, 1))
        if want == 1:
            return {
                "method": "prime-parallel-multi",
                "N": N, "A": A, "B": B,
                "num_requested": want, "num_found": 1,
                "solutions": [{
                    "method": "prime", "x_mod_N": 1 % N, "y_mod_N": 1 % N,
                    "k": 0, "T": 2, "T_probable_prime": True, "x": 1, "y": 1,
                    "note": "Even-B special case: T=2"
                }],
                "jobs": jobs, "chunk": chunk, "sieve_bound": sieve_bound,
            }

    fut_meta = {}
    exe = ProcessPoolExecutor(max_workers=jobs) if jobs and jobs > 1 else None
    try:
        if exe:
            for base in range(k_start, k_limit, chunk):
                k_hi = min(base + chunk, k_limit + 1)
                fut = exe.submit(_scan_chunk_multi, (N, A, B, base, k_hi, skips, seed, mr_rounds, want, verbose))
                fut_meta[fut] = (base, k_hi)
            collected: List[Tuple[int,int,int,int]] = []
            for fut in as_completed(fut_meta):
                arr = fut.result() or []
                collected.extend(arr)
                if len(collected) + len(pres) >= want:
                    for f in fut_meta:
                        f.cancel()
                    try:
                        exe.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        exe.shutdown(wait=False)
                    break
            pres.extend(collected)
        else:
            for res in _prime_route_iter(N, A, B, k_start, k_limit, sieve_bound, seed, mr_rounds, verbose, want):
                pres.append((res["k"], res["T"], res["x"], res["y"]))
                if len(pres) >= want:
                    break
    finally:
        if exe:
            try:
                exe.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                exe.shutdown(wait=False)

    pres.sort(key=lambda z: z[0])
    sols = []
    for (k, T, x0, y0) in pres[:want]:
        sols.append({
            "method": "prime",
            "x_mod_N": x0 % N,
            "y_mod_N": y0 % N,
            "k": k,
            "T": T,
            "T_probable_prime": True,
            "x": x0,
            "y": y0,
            "sieve_bound": sieve_bound,
            "mr_rounds": mr_rounds,
            "k_start": k_start,
            "k_limit": k_limit,
            "seed": seed,
        })
    return {
        "method": "prime-parallel-multi",
        "N": N, "A": A, "B": B,
        "num_requested": want,
        "num_found": len(sols),
        "solutions": sols,
        "jobs": jobs,
        "chunk": chunk,
        "sieve_bound": sieve_bound,
    }

# ---------- Verify with provenance, t-recovery, gcd sniffs ----------
def check_pair(N: int, x: int, y: int, A: int = 1, B: int = 1,
               with_T_checks: bool = True, seed: int = None, mr_rounds: int = 40):
    if N <= 1 or N % 2 == 0: raise ValueError("N must be an odd integer >= 3.")
    xN, yN = x % N, y % N
    mod_val = (pow(xN, 2, N) + (A * pow(yN, 2, N)) % N) % N
    ok_mod = (mod_val == (B % N))

    S = x * x + A * y * y
    fourN = 4 * N
    mod_4N = (pow(x, 2, fourN) + (A * pow(y, 2, fourN)) % fourN - (B % fourN)) % fourN
    div_ok = (mod_4N == 0)
    k = None
    T = None
    T_checked = False
    prime_T = None
    minusA_jacobi = None
    minusA_is_residue_mod_T = None

    if div_ok:
        T = S
        if (T - B) % (4 * N) == 0:
            k = (T - B) // (4 * N)

    if div_ok and with_T_checks and T is not None and T >= 2:
        prime_T = miller_rabin(T, rounds=mr_rounds, seed=seed)
        T_checked = True
        if prime_T and T > 2 and T % 2 == 1:
            try:
                minusA_jacobi = jacobi((-A) % T, T)
                minusA_is_residue_mod_T = (minusA_jacobi == 1)
            except ValueError:
                minusA_jacobi = None
                minusA_is_residue_mod_T = None
        elif prime_T and T == 2:
            minusA_jacobi = None
            minusA_is_residue_mod_T = (A % 2 == 1)
        else:
            minusA_jacobi = None
            minusA_is_residue_mod_T = None

    # t-recovery and gcd sniffs (only meaningful for B=1 with our parametrization)
    t_recovered = None
    g1 = g2 = g3 = None
    if B % N == 1 % N:
        one_plus_x = (1 + xN) % N
        inv1px = inv_mod(one_plus_x, N)
        if inv1px is not None:
            t_recovered = (yN * inv1px) % N
        g1 = gcd((1 + xN) % N, N)
        g2 = gcd((1 - xN) % N, N)
        g3 = gcd(yN, N)

    return {
        "method": "verify",
        "N": N,
        "A": A,
        "B": B,
        "mod_ok": ok_mod,
        "x2_Ay2_mod_N": mod_val,
        "divisible_by_4N": div_ok,
        "k": k,
        "T": T,
        "T_checked": T_checked,
        "T_probable_prime": prime_T,
        "minusA_jacobi": minusA_jacobi,
        "minusA_is_residue_mod_T": minusA_is_residue_mod_T,
        "t_recovered": t_recovered,
        "gcd_sniffs": {"gcd(1+x,N)": g1, "gcd(1-x,N)": g2, "gcd(y,N)": g3},
    }

# ---------- compose (group law) ----------
def compose_two(N: int, A: int, x1: int, y1: int, x2: int, y2: int) -> Tuple[int,int]:
    X = (x1 * x2 - A * y1 * y2) % N
    Y = (x1 * y2 + y1 * x2) % N
    return X, Y

def pow_solution(N: int, A: int, x: int, y: int, e: int) -> Tuple[int,int]:
    X, Y = 1 % N, 0
    baseX, baseY = x % N, y % N
    ee = e
    if ee < 0:
        baseY = (-baseY) % N
        ee = -ee
    while ee:
        if ee & 1:
            X, Y = compose_two(N, A, X, Y, baseX, baseY)
        baseX, baseY = compose_two(N, A, baseX, baseY)
        ee >>= 1
    return X, Y

# ---------- CRT helpers ----------
def _solutions_mod_p_for_B(p: int, A: int, B: int, limit: int = 10_000) -> List[Tuple[int,int]]:
    """All solutions mod odd prime p to x^2 + A y^2 ≡ B (mod p)."""
    assert p % 2 == 1
    A %= p; B %= p
    sols = []
    for y in range(p):
        rhs = (B - (A * (y*y % p)) % p) % p
        if rhs == 0:
            sols.append((0, y))
            continue
        r = tonelli_shanks(rhs, p)
        if r is not None:
            sols.append((r % p, y))
            if r != 0:
                sols.append(((p - r) % p, y))
        if len(sols) >= limit:
            break
    # dedup
    seen = set()
    out = []
    for x,y in sols:
        key = (x%p, y%p)
        if key not in seen:
            seen.add(key); out.append(key)
    return out

def _hensel_lift_odd_p(p: int, A: int, B: int, e: int, base_sols: List[Tuple[int,int]], limit: int = 10_000) -> List[Tuple[int,int]]:
    """Lift solutions from p to p^e using linearization where possible; sample if too many."""
    A %= p
    pe = p
    sols = [(x % p, y % p) for (x,y) in base_sols]
    for n in range(1, e):
        pe_next = pe * p
        next_sols = []
        for (x, y) in sols:
            Fx = (x*x + (A * (y*y % pe_next)) % pe_next - (B % pe_next)) % pe_next
            if Fx % pe != 0:
                continue
            rhs = (-(Fx // pe)) % p
            fx = (2 * x) % p
            fy = (2 * (A % p) * (y % p)) % p
            done = False
            if fx % p != 0:
                inv = pow(fx, -1, p)
                dx = (rhs * inv) % p
                x1 = (x + pe * dx) % pe_next
                y1 = y % pe_next
                next_sols.append((x1, y1)); done=True
            if not done and fy % p != 0:
                inv = pow(fy, -1, p)
                dy = (rhs * inv) % p
                x1 = x % pe_next
                y1 = (y + pe * dy) % pe_next
                next_sols.append((x1, y1)); done=True
            if not done:
                # singular: probe a tiny grid modulo p
                for dx in range(min(3,p)):
                    for dy in range(min(3,p)):
                        x1 = (x + pe * dx) % pe_next
                        y1 = (y + pe * dy) % pe_next
                        if (x1*x1 + (A * (y1*y1 % pe_next)) % pe_next - (B % pe_next)) % pe_next == 0:
                            next_sols.append((x1, y1))
        # dedup & cap (deterministic sampling)
        seen = set()
        tmp = []
        for x,y in next_sols:
            key = (x%pe_next, y%pe_next)
            if key not in seen:
                seen.add(key); tmp.append(key)
        if len(tmp) > limit:
            rng = random.Random(p*1315423911 + (A%p)*2654435761 + (B%p)*97531 + e)
            rng.shuffle(tmp)
            tmp = tmp[:limit]
        sols = tmp
        pe = pe_next
    return sols

def _lift_2_power_solutions(A: int, B: int, e: int, limit: int = 5000) -> List[Tuple[int,int]]:
    """
    Solutions mod 2^e to x^2 + A y^2 ≡ B (mod 2^e) via stepwise doubling.
    Handles singular cases; prunes to 'limit' with deterministic sampling.
    """
    if e <= 0:
        return [(0,0)]
    # base e=1
    base = []
    for x in (0,1):
        for y in (0,1):
            if ((x*x + ((A % 2) * (y*y)) ) - (B % 2)) % 2 == 0:
                base.append((x,y))
    sols = base
    mod = 2
    for step in range(1, e):
        mod_next = mod * 2
        new = []
        for (x,y) in sols:
            for dx in (0,1):
                for dy in (0,1):
                    xx = (x + dx*mod) % mod_next
                    yy = (y + dy*mod) % mod_next
                    if ( (xx*xx + ( (A % mod_next) * (yy*yy % mod_next)) % mod_next) - ( (B % mod_next) ) ) % mod_next == 0:
                        new.append((xx,yy))
        # dedup & cap (deterministic sampling)
        seen = set(); tmp = []
        for x,y in new:
            key = (x%mod_next, y%mod_next)
            if key not in seen:
                seen.add(key); tmp.append(key)
        if len(tmp) > limit:
            rng = random.Random((A%mod_next)*1469598103934665603 + (B%mod_next)*1099511628211 + step)
            rng.shuffle(tmp)
            tmp = tmp[:limit]
        sols = tmp
        mod = mod_next
    return sols

def _crt_pair(a1, m1, a2, m2):
    """Return z ≡ a1 (mod m1), z ≡ a2 (mod m2) with m1,m2 coprime."""
    g = gcd(m1, m2)
    if g != 1:
        raise ValueError("Moduli not coprime in CRT.")
    inv = pow(m1, -1, m2)
    t = ((a2 - a1) % m2) * inv % m2
    return (a1 + m1 * t) % (m1 * m2)

def _crt_combine_pairs(pairs: List[List[Tuple[int,int]]], moduli: List[int], cap: int = 10000) -> List[Tuple[int,int]]:
    """
    Combine per-modulus solution lists into modulus product via CRT, coordinate-wise.
    Cap to avoid explosion (deterministically).
    """
    if not pairs:
        return []
    acc = list(pairs[0])
    acc_mod = moduli[0]
    for idx in range(1, len(pairs)):
        cur = pairs[idx]
        m2 = moduli[idx]
        acc2 = []
        for (x1,y1) in acc:
            for (x2,y2) in cur:
                X = _crt_pair(x1, acc_mod, x2, m2)
                Y = _crt_pair(y1, acc_mod, y2, m2)
                acc2.append((X,Y))
                if len(acc2) >= cap:
                    break
            if len(acc2) >= cap:
                break
        acc = acc2
        acc_mod *= m2
        if not acc:
            break
    # dedup
    seen = set(); out=[]
    for x,y in acc:
        key=(x%acc_mod,y%acc_mod)
        if key not in seen:
            seen.add(key); out.append(key)
    return out

def _validate_factors(pe_list, primality_rounds=20):
    N_from = 1
    for p, e in pe_list:
        if p < 2 or e < 1:
            raise ValueError(f"Invalid factor specification p={p}, e={e}.")
        if p != 2 and not miller_rabin(p, rounds=primality_rounds, seed=1):
            raise ValueError(f"Factor p={p} does not look prime.")
        N_from *= pow(p, e)
    return N_from

def parse_factors(s: str) -> List[Tuple[int,int]]:
    """
    Parse like "3^2,5^1,2^3" into [(3,2),(5,1),(2,3)]
    """
    out=[]
    for part in s.split(","):
        part=part.strip()
        if not part: continue
        if "^" in part:
            p,e = part.split("^",1)
            out.append((int(p), int(e)))
        else:
            out.append((int(part), 1))
    return out

def crt_solve(A: int, B: int, factors: List[Tuple[int,int]], limit_per_prime: int = 5000, cap_total: int = 50000, verbose: int = 0):
    """
    Solve x^2 + A y^2 ≡ B (mod N) where N = ∏ p^e via per-prime-power solutions + CRT.
    p odd: base mod p via Tonelli, then Hensel to p^e.
    p=2: stepwise doubling enumeration up to e (with pruning).
    """
    log, summary = _mk_logger(verbose)
    per = []
    mods = []
    for (p,e) in factors:
        if p == 2:
            sols = _lift_2_power_solutions(A, B, e, limit=limit_per_prime)
            per.append(sols)
            mods.append(2**e)
            summary(f"[crt] p=2^{e}, found {len(sols)} solutions")
        else:
            base = _solutions_mod_p_for_B(p, A, B, limit=limit_per_prime)
            if not base:
                summary(f"[crt] no solutions modulo p={p}")
                return {"method":"crt", "A":A, "B":B, "factors":factors, "num_found":0, "solutions":[]}
            if e > 1:
                lift = _hensel_lift_odd_p(p, A, B, e, base, limit=limit_per_prime)
            else:
                lift = base
            per.append(lift)
            mods.append(p**e)
            summary(f"[crt] p={p}^{e}, base={len(base)}, lifted={len(lift)}")
        if sum(len(x) for x in per) > cap_total*2:
            summary(f"[crt] early cap trigger to avoid explosion")
            break
    combos = _crt_combine_pairs(per, mods, cap=cap_total)
    Nprod = 1
    for m in mods: Nprod *= m
    return {"method":"crt", "A":A, "B":B, "factors":factors, "num_found":len(combos), "solutions":combos, "N": Nprod}

# ---------- batch over A ----------
def _batch_one_A(task):
    (mode, N, A, B, k_start, k_limit, sieve_bound, num_solutions,
     jobs_per_A, chunk, seed, mr_rounds, verbose, param_tries, unique_only) = task
    if mode == "param":
        return {"A": A, "out": parametric_unit_multi(N, A, num_solutions=num_solutions, max_tries=param_tries, seed=seed, unique_only=unique_only, verbose=verbose)}
    elif mode == "prime":
        if jobs_per_A and jobs_per_A > 1:
            return {"A": A, "out": find_xy_mod_N_prime_parallel_multi(N, A, B, num_solutions, k_start, k_limit, jobs_per_A, chunk, sieve_bound, seed, mr_rounds, verbose)}
        else:
            return {"A": A, "out": find_xy_mod_N_prime_multi(N, A, B, num_solutions, k_start, k_limit, sieve_bound, seed, mr_rounds, verbose)}
    else:
        return {"A": A, "error": "unsupported batch mode"}

def run_batch_over_A(mode: str, N: int, A_list: List[int], B: int,
                     k_start: int, k_limit: int, sieve_bound: Optional[int],
                     num_solutions: int, jobs_for_A: int, jobs_per_A: int, chunk: int,
                     seed: Optional[int], mr_rounds: int, verbose: int,
                     param_tries: int, unique_only: bool):
    if jobs_for_A is None or jobs_for_A <= 0:
        try:
            jobs_for_A = max(1, os.cpu_count() or 1)
        except Exception:
            jobs_for_A = 1
    tasks = []
    for A in A_list:
        tasks.append( (mode, N, A, B, k_start, k_limit, sieve_bound, num_solutions,
                       jobs_per_A, chunk, seed, mr_rounds, verbose, param_tries, unique_only) )
    outs = []
    if jobs_for_A == 1:
        for t in tasks:
            outs.append(_batch_one_A(t))
    else:
        with ProcessPoolExecutor(max_workers=jobs_for_A) as exe:
            futs = [exe.submit(_batch_one_A, t) for t in tasks]
            for fut in as_completed(futs):
                outs.append(fut.result())
    return {"method":"batch", "mode":mode, "N":N, "B":B, "A_values":A_list, "results":outs}

# ---------- CLI & emit ----------
def _emit(obj, args):
    if getattr(args, "out", None):
        with open(args.out, 'w', newline='') as f:
            if getattr(args, "csv", False):
                _emit_csv(obj, f, args.csv_fields)
            else:
                json.dump(obj, f, indent=(2 if args.pretty else None))
    if getattr(args, "json", False) or not getattr(args, "csv", False):
        print(json.dumps(obj, indent=(2 if args.pretty else None)))
    elif getattr(args, "csv", False):
        _emit_csv(obj, sys.stdout, args.csv_fields)

def _emit_csv(obj, fh, fields: List[str]):
    w = csv.writer(fh)
    if "solutions" in obj:
        rows = obj["solutions"]
        if not rows:
            w.writerow(fields); return
        w.writerow(fields)
        for r in rows:
            w.writerow([r.get(k, "") for k in fields])
    elif obj.get("method") == "batch":
        w.writerow(["A", "json"])
        for item in obj.get("results", []):
            A = item.get("A")
            w.writerow([A, json.dumps(item, separators=(",",":"))])
    else:
        w.writerow(["json"])
        w.writerow([json.dumps(obj)])

def _parse_range_list(text: str) -> List[int]:
    """Parse "1,3,5-8,11" => [1,3,5,6,7,8,11]"""
    out=[]
    for part in text.split(","):
        part=part.strip()
        if not part: continue
        if "-" in part:
            a,b = part.split("-",1)
            a=int(a); b=int(b)
            out.extend(range(a, b+1))
        else:
            out.append(int(part))
    return out

def main():
    ap = argparse.ArgumentParser(description="Solutions to x^2 + A*y^2 ≡ B (mod N).")
    ap.add_argument("--rsa2048", action="store_true", help="Use RSA-2048 modulus for N.")
    ap.add_argument("--seed", type=int, help="Seed for random (reproducibility).")
    ap.add_argument("--json", action="store_true", help="Print JSON output.")
    ap.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    ap.add_argument("--out", type=str, help="Write output to this file (JSON or CSV).")
    ap.add_argument("--csv", action="store_true", help="Emit CSV instead of JSON for solutions.")
    ap.add_argument("--csv_fields", type=str, nargs="*", default=["k","T","x","y","x_mod_N","y_mod_N"], help="Fields to include in CSV.")
    ap.add_argument("--verbose", "-v", action="count", default=0, help="-v for summary, -vv per-item (capped), -vvv uncapped.")

    sub = ap.add_subparsers(dest="mode", required=True)

    # param
    sp_param = sub.add_parser("param", help="Fast parametrization sampler (B=1; may reveal a factor).")
    sp_param.add_argument("--N", type=int)
    sp_param.add_argument("--A", type=int, default=1)
    sp_param.add_argument("--num_solutions", type=int, default=1)
    sp_param.add_argument("--tries", type=int, default=1000)
    sp_param.add_argument("--unique_only", action="store_true", help="Deduplicate (x,y). (Default if neither flag set.)")
    sp_param.add_argument("--allow_duplicates", action="store_true", help="Allow duplicate (x,y).")
    sp_param.add_argument("--mr_rounds", type=int, default=40)  # unused in param; kept for symmetry

    # prime
    sp_prime = sub.add_parser("prime", help="Search T=4kN+B (B odd or B=2) prime-like + Cornacchia.")
    sp_prime.add_argument("--N", type=int)
    sp_prime.add_argument("--A", type=int, default=1)
    sp_prime.add_argument("--B", type=int, default=1)
    sp_prime.add_argument("--num_solutions", type=int, default=1)
    sp_prime.add_argument("--k_start", type=int, default=1)
    sp_prime.add_argument("--k_limit", type=int, default=1_000_000)
    sp_prime.add_argument("--sieve_bound", type=int, default=0, help="Adaptive if 0.")
    sp_prime.add_argument("--jobs", type=int, default=1, help=">1 enables multiprocessing")
    sp_prime.add_argument("--chunk", type=int, default=50_000)
    sp_prime.add_argument("--mr_rounds", type=int, default=40)

    # verify
    sp_verify = sub.add_parser("verify", help="Verify (x,y) and recover provenance.")
    sp_verify.add_argument("--N", type=int)
    sp_verify.add_argument("--A", type=int, default=1)
    sp_verify.add_argument("--B", type=int, default=1)
    sp_verify.add_argument("x", type=int)
    sp_verify.add_argument("y", type=int)
    sp_verify.add_argument("--noT", action="store_true", help="Skip T primality / residue checks.")
    sp_verify.add_argument("--mr_rounds", type=int, default=40)

    # compose
    sp_comp = sub.add_parser("compose", help="Compose solutions (x,y) under Z[sqrt(-A)] mod N; or power.")
    sp_comp.add_argument("--N", type=int)
    sp_comp.add_argument("--A", type=int, default=1)
    sp_comp.add_argument("--pairs", type=int, nargs="+", help="Space-separated x1 y1 x2 y2 ...")
    sp_comp.add_argument("--power", type=int, help="If set, compute (x,y)^e for the first pair.")
    sp_comp.add_argument("--mr_rounds", type=int, default=40)

    # crt
    sp_crt = sub.add_parser("crt", help="Solve modulo factored N via per prime-power solutions + CRT.")
    sp_crt.add_argument("--A", type=int, default=1)
    sp_crt.add_argument("--B", type=int, default=1)
    sp_crt.add_argument("--factors", type=str, required=True, help='Like "3^1,5^1,2^3" meaning 3*5*8.')
    sp_crt.add_argument("--limit_per_prime", type=int, default=5000)
    sp_crt.add_argument("--cap_total", type=int, default=50000)
    sp_crt.add_argument("--mr_rounds", type=int, default=40)

    # batch
    sp_batch = sub.add_parser("batch", help="Run param/prime across multiple A values.")
    sp_batch.add_argument("--modeA", choices=["param","prime"], required=True)
    sp_batch.add_argument("--N", type=int)
    sp_batch.add_argument("--A_values", type=str, required=True, help='Comma/range, e.g. "1,3,5-10"')
    sp_batch.add_argument("--B", type=int, default=1)
    sp_batch.add_argument("--num_solutions", type=int, default=1)
    sp_batch.add_argument("--k_start", type=int, default=1)
    sp_batch.add_argument("--k_limit", type=int, default=1_000_000)
    sp_batch.add_argument("--sieve_bound", type=int, default=0)
    sp_batch.add_argument("--jobs_for_A", type=int, default=1)
    sp_batch.add_argument("--jobs_per_A", type=int, default=1)
    sp_batch.add_argument("--chunk", type=int, default=50_000)
    sp_batch.add_argument("--param_tries", type=int, default=1000)
    sp_batch.add_argument("--unique_only", action="store_true")
    sp_batch.add_argument("--mr_rounds", type=int, default=40)

    # hybrid
    sp_hyb = sub.add_parser("hybrid", help="Try param first (fast, B=1); if no hit/factor, fall back to prime.")
    sp_hyb.add_argument("--N", type=int)
    sp_hyb.add_argument("--A", type=int, default=1)
    sp_hyb.add_argument("--num_solutions", type=int, default=1)
    sp_hyb.add_argument("--tries", type=int, default=1000)
    sp_hyb.add_argument("--k_start", type=int, default=1)
    sp_hyb.add_argument("--k_limit", type=int, default=1_000_000)
    sp_hyb.add_argument("--sieve_bound", type=int, default=0)
    sp_hyb.add_argument("--jobs", type=int, default=1)
    sp_hyb.add_argument("--chunk", type=int, default=50_000)
    sp_hyb.add_argument("--mr_rounds", type=int, default=40)

    # selftest
    sp_self = sub.add_parser("selftest", help="Run a few quick smoke tests and print JSON.")

    args = ap.parse_args()
    if args.rsa2048:
        setattr(args, "N", RSA_2048_N)
    elif args.mode not in ("crt","batch","selftest") and getattr(args, "N", None) is None:
        raise SystemExit("Error: supply --N or use --rsa2048.")

    # Dispatch
    if args.mode == "param":
        # unique_only default: True unless --allow_duplicates set
        unique_only = True
        if getattr(args, "allow_duplicates", False):
            unique_only = False
        if getattr(args, "unique_only", False):
            unique_only = True
        out = parametric_unit_multi(args.N, args.A, num_solutions=args.num_solutions, max_tries=args.tries,
                                    seed=args.seed, unique_only=unique_only, verbose=args.verbose)
        _emit(out, args)

    elif args.mode == "prime":
        if args.jobs and args.jobs > 1:
            out = find_xy_mod_N_prime_parallel_multi(args.N, args.A, args.B, args.num_solutions,
                                                     args.k_start, args.k_limit, args.jobs, args.chunk,
                                                     args.sieve_bound, args.seed, args.mr_rounds, args.verbose)
        else:
            out = find_xy_mod_N_prime_multi(args.N, args.A, args.B, args.num_solutions,
                                            args.k_start, args.k_limit, args.sieve_bound,
                                            args.seed, args.mr_rounds, args.verbose)
        _emit(out, args)

    elif args.mode == "verify":
        out = check_pair(args.N, args.x, args.y, args.A, args.B, with_T_checks=(not args.noT), seed=args.seed, mr_rounds=args.mr_rounds)
        _emit(out, args)

    elif args.mode == "compose":
        if not args.pairs or len(args.pairs) < 2:
            raise SystemExit("compose: provide --pairs 'x1 y1 [x2 y2 ...]'")
        N, A = args.N, args.A
        vals = args.pairs
        pairs = list(zip(vals[0::2], vals[1::2]))
        if args.power is not None:
            x,y = pairs[0]
            X,Y = pow_solution(N, A, x, y, args.power)
            out = {"method":"compose", "N":N, "A":A, "input":pairs[0], "power":args.power, "result":(X,Y)}
        else:
            X, Y = pairs[0]
            for (x2,y2) in pairs[1:]:
                X, Y = compose_two(N, A, X, Y, x2, y2)
            out = {"method":"compose", "N":N, "A":A, "input":pairs, "result":(X,Y)}
        _emit(out, args)

    elif args.mode == "crt":
        pe = parse_factors(args.factors)
        N_from = _validate_factors(pe)
        out = crt_solve(args.A, args.B, pe, limit_per_prime=args.limit_per_prime, cap_total=args.cap_total, verbose=args.verbose)
        out["N_from_factors"] = N_from
        _emit(out, args)

    elif args.mode == "batch":
        A_list = _parse_range_list(args.A_values)
        out = run_batch_over_A(args.modeA, args.N, A_list, args.B,
                               args.k_start, args.k_limit, args.sieve_bound,
                               args.num_solutions, args.jobs_for_A, args.jobs_per_A, args.chunk,
                               args.seed, args.mr_rounds, args.verbose, args.param_tries, args.unique_only)
        _emit(out, args)

    elif args.mode == "hybrid":
        p = parametric_unit_multi(args.N, args.A, num_solutions=args.num_solutions, max_tries=args.tries,
                                  seed=args.seed, unique_only=True, verbose=args.verbose)
        if p.get("num_found", 0) > 0 or p.get("revealed_factors"):
            _emit({"method":"hybrid", "phase":"param", "param":p}, args)
        else:
            if args.jobs and args.jobs > 1:
                out = find_xy_mod_N_prime_parallel_multi(args.N, args.A, 1, args.num_solutions,
                                                         args.k_start, args.k_limit, args.jobs, args.chunk,
                                                         args.sieve_bound, args.seed, args.mr_rounds, args.verbose)
            else:
                out = find_xy_mod_N_prime_multi(args.N, args.A, 1, args.num_solutions,
                                                args.k_start, args.k_limit, args.sieve_bound,
                                                args.seed, args.mr_rounds, args.verbose)
            _emit({"method":"hybrid", "phase":"prime", "prime":out}, args)

    elif args.mode == "selftest":
        # Very small and quick checks
        results = {}
        # param
        results["param"] = parametric_unit_multi(15, 1, num_solutions=1, max_tries=200, seed=42, unique_only=True, verbose=0)
        # prime N=3 -> k=1, T=13
        results["prime"] = find_xy_mod_N_prime_multi(3, 1, 1, num_solutions=1, k_start=1, k_limit=10, seed=1, mr_rounds=20, verbose=0)
        # verify (6,5) mod 15
        results["verify"] = check_pair(15, 6, 5, 1, 1, with_T_checks=True, seed=1, mr_rounds=20)
        # crt for 15 = 3*5
        results["crt"] = crt_solve(1, 1, [(3,1),(5,1)], limit_per_prime=1000, cap_total=10000, verbose=0)
        print(json.dumps({"method":"selftest","results":results}, indent=2))
    else:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
