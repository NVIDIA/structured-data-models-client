# Label sums that do not depend on row order

## Problem

Labels are 32-bit floats, as the model takes them.
`SUM` and `AVG` of a float column were added one value at a time in the order the source returned the rows.
Sources return rows in different orders, so one query could give different labels on different sources.
Usually only the last digit differed; with large values that cancel (1e8, -1e8, 3.3), a true 3.3 could come back as something else.
An integer `SUM` wrapped past the 64-bit range and turned negative, and an integer `AVG` depended on row order.

## Rule

A sum or a mean is computed exactly, then rounded once to a 32-bit float (to nearest, ties to even).
So the label never depends on row order or on the source.

- Float values are read at 32 bits, as the old client reads them, then added with no rounding at all.
- Integers are added exactly, as decimals already are, so they never wrap.
- A mean is the exact sum divided by the count, rounded once.
- Infinities: one kind gives itself, both kinds give NaN. NaN rows have no value and are skipped.
- An exact zero sum is +0. A sum past the 32-bit range is an infinity.
- `MIN` and `MAX` treat -0 as below +0, so the row order never decides between them.

## Where the fix lives

One place: the label code in `sdm-engine` (`labels.rs`), used for every source.
Floats go through `FloatSum`, a fixed-point sum in units of 2**-149 (the smallest 32-bit float step) held in six 64-bit words.
Integers go through the existing exact decimal sum at scale 0.
The row sort in `fold` and the two order-dependent (Kahan) sums are gone.
Nothing changes in Python, Java or the request.

## Limit

Two sources that store different values give different labels: a column stored as 64-bit floats on one source and 32-bit floats on another is not the same data.

## Tests

Rust: large values that cancel, in every order; a midpoint rounds to even and a little past it rounds up; a mean of 4/3; the smallest steps; 500 random values in 20 shuffled orders give identical bits for `SUM` and `AVG`; infinities; -0 and +0; an integer sum past 2**63.
Python: the same rows in shuffled order give identical labels on every source.
