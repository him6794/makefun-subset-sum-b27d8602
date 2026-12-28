import os
import sys
from math import gcd

# Fewest elements summing exactly to S, per instance, as fast as possible.
# Strategy per instance:
#   1. Drop elements > S, divide by gcd(all elements, S).
#   2. Single element == S -> 1; pair via set lookup -> 2.
#   3. Top-k decision DFS for k = ceil(S/max), +1, +2 (suffix-sum pruning).
#   4. One-pass bitset reachability -> -1 if S unreachable.
#   5. Bitset DP by count (dp[k] = sums with exactly k elements).

sys.setrecursionlimit(10000)


class _Budget(Exception):
    pass


def _can_pick(items, pref, suf, n, k, S, budget):
    """Can k elements from items (sorted descending) sum to S?
    Returns True/False, or None when the node budget ran out.
    pref[i] = sum(items[:i]); suf[j] = sum(items[j:])."""
    count = [0]

    def dfs(i, left, rem):
        count[0] += 1
        if count[0] > budget:
            raise _Budget
        if left == 0:
            return rem == 0
        if i >= n or n - i < left:
            return False
        if rem > pref[i + left] - pref[i] or rem < suf[n - left]:
            return False
        v = items[i]
        if v <= rem and dfs(i + 1, left - 1, rem - v):
            return True
        return dfs(i + 1, left, rem)

    try:
        return dfs(0, k, S)
    except _Budget:
        return None


def _solve_one(nums, S):
    if S <= 0:
        return 0 if S == 0 else -1
    items = [v for v in nums if 0 < v <= S]
    if not items:
        return -1
    g = 0
    for v in items:
        g = gcd(g, v)
        if g == 1:
            break
    g = gcd(g, S)
    if g > 1:
        S //= g
        items = [v // g for v in items]
    items.sort(reverse=True)
    if items[0] == S:
        return 1
    # Pair check.
    sset = set(items)
    seen = set()
    for v in items:
        if v in seen:
            continue
        seen.add(v)
        if S - v in sset and S - v != v:
            return 2
        if S - v == v and items.count(v) >= 2:
            return 2
    n = len(items)
    if n == 1:
        return -1
    mask = (1 << (S + 1)) - 1
    # Reachability: one bitset pass (cheap; settles -1 early).
    bits = 1
    for v in items:
        bits |= (bits << v) & mask
        if (bits >> S) & 1:
            break
    if not ((bits >> S) & 1):
        return -1
    k0 = -(-S // items[0])  # ceil(S / max)
    # Top-k decision DFS for small k near the lower bound.
    if k0 <= 2:
        pref = [0] * (n + 1)
        for i, v in enumerate(items):
            pref[i + 1] = pref[i] + v
        suf = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suf[i] = suf[i + 1] + items[i]
        for k in range(k0, min(n, min(8, k0 + 1)) + 1):
            r = _can_pick(items, pref, suf, n, k, S, 800)
            if r is True:
                return k
            if r is None:
                break
    # DP by count. dp[k] = bitset of sums with exactly k elements.
    # Group equal values and binary-split them (1, 2, 4, ...) so a
    # value with multiplicity c needs only log2(c) DP passes instead
    # of c. Items stay descending, so a small answer tends to appear
    # early; after each pass, shrink `best` and only update k < best.
    sbit = 1 << S
    dp = [0] * (n + 1)
    dp[0] = 1
    best = n + 1
    groups = []
    j = 0
    while j < n:
        t = j + 1
        while t < n and items[t] == items[j]:
            t += 1
        groups.append((items[j], t - j))
        j = t
    passes = []
    for v, c in groups:
        take = 1
        while c:
            take = min(take, c)
            passes.append((v * take, take))
            c -= take
            take <<= 1
    used_items = 0
    for v, cnt in passes:
        # Items already consumed (including this pass's cnt) bound k.
        used_items += cnt
        hi = min(used_items, best - 1)
        if hi <= 0:
            continue
        _dp = dp
        for k in range(hi, cnt - 1, -1):
            src = _dp[k - cnt]
            if src:
                _dp[k] |= (src << v) & mask
        if hi >= k0:
            for k in range(max(k0, cnt), min(best, hi + 1)):
                if _dp[k] & sbit:
                    best = k
                    break
        if best == k0:
            return best
    return best if best <= n else -1


def _solve_bytes(data):
    tokens = data.split()
    answers = []
    i = 0
    ntok = len(tokens)
    while i < ntok:
        t = int(tokens[i])
        i += 1
        for _ in range(t):
            if i + 1 >= ntok:
                break
            n = int(tokens[i])
            S = int(tokens[i + 1])
            i += 2
            nums = [int(x) for x in tokens[i:i + n]]
            i += n
            answers.append(str(_solve_one(nums, S)))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        names = sorted(x for x in os.listdir(in_dir) if x.endswith(".in"))
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), "rb") as fh:
                    data = fh.read()
                answers = _solve_bytes(data)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write("\n".join(answers) + "\n")
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write("\n".join(_solve_bytes(data)) + "\n")


if __name__ == "__main__":
    main()
