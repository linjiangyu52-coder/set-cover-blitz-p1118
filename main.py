#!/usr/bin/env python3
"""Exact minimum set cover, least CPU.

Angle: price every element once, then spend the search proving that
one subset fewer cannot work.  Element prices come from a fractional
packing (each subset's prices sum to at most 1), built by scaling an
inverse-size guess to feasibility and polishing it with coordinate
ascent, so the total price of the uncovered elements is a lower
bound on the subsets still needed at every node of the search, for
the cost of subtracting the price of what a chosen subset covers.
Prices of arbitrary element sets are read from chunk tables (four
10-bit lookups), never summed bit by bit in the hot loop.

Around that bound: kernelize first (drop empty, duplicate and
dominated subsets; force the unique subset of an element covered
once; repeat), take the better of a count-greedy and a price-greedy
cover as the upper bound, then run a decision search for
k = lower bound, lower bound + 1, ... branching on the rarest
uncovered element, discarding candidate subsets whose newly covered
part is contained in another candidate's, checking each child
against the price and counting bounds before recursing into it, and
memoizing failed residuals with the largest k they defeated.  Near
the leaves a packing bound (elements no two of which share a subset
each need a distinct subset) takes over.
"""

import os
import sys
from sys import setrecursionlimit

setrecursionlimit(10000)

# Index of the lowest set bit, for 16-bit chunks.
LOWBIT = [0] * 65536
for _x in range(1, 65536):
    LOWBIT[_x] = (_x & -_x).bit_length() - 1


def kernelize(universe, subsets):
    """Return (forced_count, remaining_mask, masks) or None if impossible."""
    full = (1 << universe) - 1
    masks = []
    seen = set()
    covered = 0
    for mask in subsets:
        mask &= full
        if mask and mask not in seen:
            seen.add(mask)
            masks.append(mask)
            covered |= mask
    if covered != full:
        return None

    forced = 0
    remaining = full
    while masks and remaining:
        # Drop subsets dominated on the remainder.
        masks.sort(key=lambda m: -(m & remaining).bit_count())
        kept = []
        for mask in masks:
            rest = mask & remaining
            for big in kept:
                if rest & ~(big & remaining) == 0:
                    break
            else:
                kept.append(mask)
        masks = kept
        # Force subsets that alone cover some remaining element.
        once = 0
        twice = 0
        for mask in masks:
            hit = mask & remaining
            twice |= once & hit
            once |= hit
        singles = once & ~twice
        if not singles:
            break
        chosen = [m for m in masks if m & singles]
        for mask in chosen:
            remaining &= ~mask
        forced += len(chosen)
        masks = [m for m in masks if m & remaining]
    return forced, remaining, masks


def solve_one(universe, subsets):
    """Minimum number of subsets covering {0..universe-1}, or -1."""
    kern = kernelize(universe, subsets)
    if kern is None:
        return -1
    forced, remaining, masks = kern
    if not remaining:
        return forced

    # Renumber remaining elements by ascending degree: the lowest set
    # bit of a residual is then a rarest uncovered element.
    degree = [0] * universe
    for mask in masks:
        m = mask & remaining
        while m:
            bit = m & -m
            degree[bit.bit_length() - 1] += 1
            m ^= bit
    elems = []
    rest = remaining
    while rest:
        bit = rest & -rest
        elems.append(bit.bit_length() - 1)
        rest ^= bit
    elems.sort(key=lambda e: degree[e])
    pos = {e: i for i, e in enumerate(elems)}
    n = len(elems)
    sets = []
    set_elems = []
    for mask in masks:
        m = mask & remaining
        new = 0
        members = []
        while m:
            bit = m & -m
            p = pos[bit.bit_length() - 1]
            new |= 1 << p
            members.append(p)
            m ^= bit
        if new:
            sets.append(new)
            set_elems.append(members)
    goal = (1 << n) - 1
    by_elem = [[] for _ in range(n)]
    conflict = [0] * n
    for si, members in enumerate(set_elems):
        mask = sets[si]
        for e in members:
            by_elem[e].append(si)
            conflict[e] |= mask
    max_size = max(len(m) for m in set_elems)

    # --- Element prices: fractional packing by scaled init + ascent.
    price = [0.0] * n
    for e in range(n):
        lst = by_elem[e]
        price[e] = len(lst) / sum(len(set_elems[si]) for si in lst)
    load = [0.0] * len(sets)
    for si, members in enumerate(set_elems):
        load[si] = sum(price[e] for e in members)
    peak = max(load)
    if peak > 1.0:
        price = [p / peak for p in price]
        load = [x / peak for x in load]
    order = list(range(n))  # already rarest-first
    for sweep in range(3):
        for e in (order if sweep % 2 == 0 else order[::-1]):
            slack = 1.0
            for si in by_elem[e]:
                v = 1.0 - load[si]
                if v < slack:
                    slack = v
            if slack > 1e-12:
                price[e] += slack
                for si in by_elem[e]:
                    load[si] += slack
    total_price = sum(price)

    # Chunk tables: price of any element mask in four lookups.
    tables = []
    for base in range(0, 40, 10):
        tab = [0.0] * 1024
        for x in range(1, 1024):
            bit = x & -x
            i = bit.bit_length() - 1
            tab[x] = tab[x ^ bit] + (price[base + i] if base + i < n else 0.0)
        tables.append(tab)
    t0, t1, t2, t3 = tables

    def packing_lb(uncovered):
        count = 0
        rest = uncovered
        while rest:
            bit = rest & -rest
            count += 1
            rest &= ~conflict[bit.bit_length() - 1]
        return count

    # --- Upper bounds: count-greedy and price-greedy.
    def greedy(by_price):
        uncovered = goal
        count = 0
        while uncovered:
            best = -1
            best_key = -1.0
            for si, mask in enumerate(sets):
                gain = mask & uncovered
                if not gain:
                    continue
                if by_price:
                    key = (t0[gain & 1023] + t1[(gain >> 10) & 1023]
                           + t2[(gain >> 20) & 1023] + t3[(gain >> 30) & 1023])
                else:
                    key = gain.bit_count()
                if key > best_key:
                    best_key = key
                    best = si
            uncovered &= ~sets[best]
            count += 1
        return count

    upper = min(greedy(False), greedy(True))
    lower = int(total_price + 1.0 - 1e-9)  # ceil, tolerant
    if total_price > lower:
        lower += 1
    counting = -(-n // max_size)
    if counting > lower:
        lower = counting
    pack = packing_lb(goal)
    if pack > lower:
        lower = pack
    if lower >= upper:
        return forced + upper

    failed = {}  # residual -> largest k proven impossible
    lowbit = LOWBIT

    def can(uncovered, k, price_left,
            sets=sets, by_elem=by_elem, conflict=conflict, failed=failed,
            t0=t0, t1=t1, t2=t2, t3=t3, max_size=max_size, lowbit=lowbit):
        if not uncovered:
            return True
        if k == 0 or price_left > k + 1e-9:
            return False
        if uncovered.bit_count() > k * max_size:
            return False
        seen_k = failed.get(uncovered)
        if seen_k is not None and k <= seen_k:
            return False
        lo = uncovered & 65535
        if lo:
            e = lowbit[lo]
        else:
            mid = (uncovered >> 16) & 65535
            e = 16 + lowbit[mid] if mid else 32 + lowbit[(uncovered >> 32) & 65535]
        if k == 1:
            for si in by_elem[e]:
                if sets[si] & uncovered == uncovered:
                    return True
            failed[uncovered] = 1
            return False
        if k <= 3:
            # Packing bound near the leaves.
            count = 0
            rest = uncovered
            while rest:
                bit = rest & -rest
                count += 1
                rest &= ~conflict[bit.bit_length() - 1]
            if count > k:
                failed[uncovered] = k
                return False
        # Candidates covering e, best gain first, dominated gains cut.
        cands = []
        for si in by_elem[e]:
            mask = sets[si]
            gain = mask & uncovered
            cands.append((-gain.bit_count(), gain, mask))
        cands.sort()
        kept_gains = []
        child_k = k - 1
        child_cap = child_k * max_size
        for _, gain, mask in cands:
            dominated = False
            for other in kept_gains:
                if gain & ~other == 0:
                    dominated = True
                    break
            if dominated:
                continue
            kept_gains.append(gain)
            removed = (t0[gain & 1023] + t1[(gain >> 10) & 1023]
                       + t2[(gain >> 20) & 1023] + t3[(gain >> 30) & 1023])
            child_price = price_left - removed
            if child_price > child_k + 1e-9:
                continue
            child = uncovered & ~mask
            if child.bit_count() > child_cap:
                continue
            if can(child, child_k, child_price):
                return True
        if seen_k is None or k > seen_k:
            failed[uncovered] = k
        return False

    for k in range(lower, upper):
        if can(goal, k, total_price):
            return forced + k
    return forced + upper


def solve_text(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        try:
            universe = next(it)
            m = next(it)
        except StopIteration:
            break
        subsets = []
        for _ in range(m):
            try:
                k = next(it)
            except StopIteration:
                k = 0
            mask = 0
            for _ in range(k):
                try:
                    mask |= 1 << next(it)
                except StopIteration:
                    break
            subsets.append(mask)
        out.append(str(solve_one(universe, subsets)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            result = solve_text(data)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
