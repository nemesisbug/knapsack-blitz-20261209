"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Input (stdin): first line T; per test case a line "N W" followed by N lines
"weight value". Output: one line per case, the maximum total value that fits
within capacity W. The answer is always the exact optimum.

Strategy, chosen per case by size:
  * trivial filtering (zero-weight value is always taken; overweight or
    non-positive-value items are dropped),
  * DP by capacity when N*W is the cheapest exact route,
  * DP by value when N*total_value is cheaper,
  * meet-in-the-middle with Pareto pruning for moderate N and huge W,
  * branch-and-bound (density order, fractional-knapsack upper bound)
    for large N and large W.
"""

import sys
from bisect import bisect_right


def solve_capacity(items, cap):
    """DP over capacity: dp[j] = best value using capacity j."""
    dp = [0] * (cap + 1)
    for w, v in items:
        # Descending scan so each item is used at most once.
        upper = cap - w
        row = dp
        for j in range(upper, -1, -1):
            nv = row[j] + v
            if nv > row[j + w]:
                row[j + w] = nv
    return dp[cap]


def solve_value(items, cap, total_value):
    """DP over value: dp[x] = minimum weight achieving value x."""
    inf = cap + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reached = 0
    for w, v in items:
        row = dp
        for x in range(reached, -1, -1):
            nw = row[x] + w
            if nw < row[x + v]:
                row[x + v] = nw
        reached += v
    best = 0
    for x in range(total_value, -1, -1):
        if dp[x] <= cap:
            best = x
            break
    return best


def solve_mitm(items, cap):
    """Meet-in-the-middle: enumerate both halves, prune dominated pairs."""
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= cap]
        return pairs

    # Pareto frontier of the right half: weight ascending, value strictly
    # increasing, so a binary search finds the best partner for any weight.
    frontier_w = []
    frontier_v = []
    best_v = -1
    for w, v in sorted(subsets(right)):
        if v > best_v:
            frontier_w.append(w)
            frontier_v.append(v)
            best_v = v

    best = 0
    for w, v in subsets(left):
        idx = bisect_right(frontier_w, cap - w) - 1
        total = v + (frontier_v[idx] if idx >= 0 else 0)
        if total > best:
            best = total
    return best


def solve_branch_bound(items, cap):
    """Branch-and-bound in value-density order with fractional bound."""
    # Highest value per weight first: tight bounds, strong greedy seed.
    items = sorted(items, key=lambda it: it[1] / it[0], reverse=True)
    n = len(items)
    weights = [w for w, _ in items]
    values = [v for _, v in items]

    # Greedy feasible solution as the initial lower bound.
    best = 0
    room = cap
    for w, v in items:
        if w <= room:
            room -= w
            best += v

    def bound(idx, room_left, value):
        """Fractional-knapsack upper bound for items[idx:] (float)."""
        total = float(value)
        r = room_left
        for k in range(idx, n):
            w = weights[k]
            if w <= r:
                r -= w
                total += values[k]
            else:
                total += values[k] * (r / w)
                break
        return total

    # Iterative DFS; each stack entry is (index, room_left, value).
    stack = [(0, cap, 0)]
    while stack:
        idx, room_left, value = stack.pop()
        if value > best:
            best = value
        if idx >= n:
            continue
        # Prune when even the fractional relaxation cannot beat best
        # (values are integers, so a bound below best + 1 is hopeless).
        if bound(idx, room_left, value) < best + 1:
            continue
        w = weights[idx]
        # Exclude branch pushed first so the include branch runs first.
        stack.append((idx + 1, room_left, value))
        if w <= room_left:
            stack.append((idx + 1, room_left - w, value + values[idx]))
    return best


def solve_case(raw_items, cap):
    base = 0
    items = []
    for w, v in raw_items:
        if v <= 0:
            continue
        if w <= 0:
            base += v  # free value: always take it
        elif w <= cap:
            items.append((w, v))
    if not items or cap <= 0:
        return base

    n = len(items)
    total_value = sum(v for _, v in items)
    total_weight = sum(w for w, _ in items)
    if total_weight <= cap:
        return base + total_value

    cost_cap = n * cap
    cost_val = n * total_value
    dp_limit = 40_000_000

    if n <= 44 and min(cost_cap, cost_val) > 4_000_000:
        return base + solve_mitm(items, cap)
    if cost_cap <= cost_val and cost_cap <= dp_limit:
        return base + solve_capacity(items, cap)
    if cost_val <= dp_limit:
        return base + solve_value(items, cap, total_value)
    if n <= 44:
        return base + solve_mitm(items, cap)
    return base + solve_branch_bound(items, cap)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    out_lines = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n, cap = data[pos], data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            items.append((data[pos], data[pos + 1]))
            pos += 2
        out_lines.append(str(solve_case(items, cap)))
    sys.stdout.write("\n".join(out_lines))
    if out_lines:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
