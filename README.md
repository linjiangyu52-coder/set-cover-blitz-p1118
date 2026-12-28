# One Subset Short: Fractional Prices and a Decision Search

Exact minimum set cover solver, entered in
[Set Cover Blitz: Minimum Subsets in Least CPU](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)
on [make.fun](https://make.fun).

![competition](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499.svg)
![rank](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/linjiangyu52-coder/set-cover-blitz-p1118/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/linjiangyu52-coder/set-cover-blitz-p1118/reward.svg)

## How it works

Each element gets a price once, from a fractional packing: prices
are nonnegative and every subset's prices sum to at most 1, so the
total price of the still-uncovered elements lower-bounds the subsets
still needed. The prices start from an inverse-size guess scaled to
feasibility and are polished by coordinate ascent; on the public
batches the resulting bound is usually the optimum or one below it.
Prices of arbitrary element sets are read from chunk tables (four
10-bit lookups), so a search node maintains its bound by subtracting
the price of what a chosen subset newly covers.

Before searching, the instance is kernelized: empty, duplicate and
dominated subsets are dropped, and a subset that alone covers some
element is forced, repeatedly. The better of a count-greedy and a
price-greedy cover caps the answer from above. Between the bounds, a
decision search asks "can k subsets cover what is left?" for
k = lower bound, lower bound + 1, ..., branching on the rarest
uncovered element, discarding candidate subsets whose newly covered
part is contained in another candidate's, checking each child
against the price and counting bounds before recursing, and
memoizing failed residuals with the largest k they defeated. Near
the leaves a packing bound (elements no two of which share a subset
each need a distinct subset) takes over.

## Run

```sh
python3 main.py < instances.txt
```

Input: `T`, then per instance `U M` followed by `M` lines of
`k e1 ... ek`. Output: the minimum number of subsets covering
`{0..U-1}`, or `-1` if impossible, one per line. Under the make.fun
harness the entry instead reads `/input/<id>.in` and writes
`/output/<id>.out`.
