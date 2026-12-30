"""Count unordered payments by extracting one generating function coefficient."""
import os
from math import gcd

MOD = 1_000_000_007
MAX_FIELDS = 10_001
FINISH = 160

# Bitwise AND with a nonnegative table stops at its highest nonzero word.
# Every masked table has at most n+1 lanes. The initial left shifts can
# exceed this temporarily, but we trim them before applying any mask.
TOP_BYTE = [int.from_bytes((bytes(i) + b'\xff') * MAX_FIELDS, 'little')
            for i in range(5)]
TOP_FOUR = int.from_bytes(b'\0\0\0\0\xf0' * MAX_FIELDS, 'little')
UPPER = int.from_bytes(b'\xff\xff\x0f\0\0' * MAX_FIELDS, 'little')
QUOTIENT = int.from_bytes(b'\xff\x07\0\0\0' * MAX_FIELDS, 'little')


def reduce_fields(x):
    # Base B = 2**40. Each lane a is in [0,B). Approximate a/MOD from
    # below by q = floor(floor(a/2**20) * floor(B/MOD) / 2**20).
    # The two inner floors and the outer one lose in total less than
    # 2**20/MOD + 1 + 1. Thus 0 <= a-q*MOD < 2*MOD+2**20 < 2**31.
    # Here floor(B/MOD) = 1099. The first product fits in 31 bits,
    # q fits in 11 bits, and q*MOD <= a. No carry or borrow can cross
    # a boundary. Both masks discard bits shifted in from the next lane.
    scaled = ((x >> 20) & UPPER) * 1099
    return x - (((scaled >> 20) & QUOTIENT) * MOD)


def count(n, coins):
    if n == 0:
        return 1
    if coins[-1] > n:
        coins = [c for c in coins if c <= n]
    if len(coins) < 2:
        return int(bool(coins) and n % coins[0] == 0)
    if coins[0] > 1:
        d = gcd(*coins)
        if n % d:
            return 0
        if d > 1:
            n //= d
            coins = [c//d for c in coins]

    if len(coins) == 2:
        # After normalization gcd(a,b) = 1. Counts of b form one
        # residue class modulo a, bounded above by n//b.
        a, b = coins
        first = 0 if a == 1 else n * pow(b, -1, a) % a
        return (n // b - first) // a + 1

    # Lane j stores ways with gap+j still unpaid. Multiplying by (1+t**c)
    # is one shift and add on all lanes. Terms past the target fall off.
    # For odd c, split 1/(1-t**c) = (1+t**c)/(1-t**(2*c)).
    # Now every remaining denomination is even. Drop odd unpaid amounts
    # and halve everything. An odd c stays c, an even one becomes c/2.
    # Equal denominations after halving remain separate factors.
    odd = [c for c in coins if c & 1]
    even = [c >> 1 for c in coins if not c & 1]
    size = min(5, max(1, (len(odd)+5)//8))
    width = 8*size
    # The product of m distinct odd binary factors has coefficients
    # <= 2**max(0,m-3). Any three of those coins have distinct subset
    # sums (parity separates singles from pairs), and each subsequent
    # factor at most doubles the maximum. Stopping at m <= width+2
    # keeps the bound strictly below 2**width even on the last addition.
    # Omit gap empty low lanes. As the origin moves down by c the old
    # table (skip c) shifts left and the unshifted copy takes c. Drop
    # negative unpaid amounts as soon as the origin crosses zero.
    x = 1
    gap = n
    taken = 0
    for c in odd:
        x += x << (c*width)
        gap -= c
        taken += 1
        if gap <= 0 or taken == width+2:
            break
    if gap < 0:
        x >>= -gap * width
        gap = 0
    used = max(1, taken-2)
    while True:
        last = n <= FINISH
        half = n >> 1
        if last:
            # Expand each remaining multiplicity in binary. A processed
            # odd coin starts at 2*c, as do the pre-halved even coins.
            # At most one factor above half can contribute. Save those
            # for individual lookups instead of updating the whole table.
            steps = []
            singles = []
            for c in odd[taken:] + [2*v for v in odd[:taken] + even]:
                while c <= half:
                    steps.append(c)
                    c *= 2
                if c <= n:
                    singles.append(c)
            x <<= gap*width
            gap = 0
        else:
            steps = odd[taken:] if taken else odd
        taken = 0

        # Keep short tables compact across multiple halvings. Once the
        # next factors could cross zero or need a wider lane, align once
        # and use the ordinary shift-right loop for all remaining rounds.
        if gap and steps:
            if used + len(steps) <= width and sum(steps) <= gap:
                for c in steps:
                    x += x << (c*width)
                    gap -= c
                used += len(steps)
                steps = ()
            else:
                x <<= gap * width
                gap = 0

        # A count at any amount <= N is bounded by the product of
        # (1+N//c) over all original coins except the first, whose count
        # is fixed by the rest. We need no fixed width for that product.
        # Instead maintain 0 <= lane < 2**used, used <= width, even for
        # k=100, N=10000. Projection only selects lanes. Each shift-add
        # needs at most one more bit. If full, prove 8 or 4 bits clear,
        # widen, or reduce to 31 bits BEFORE adding. Reduction preserves
        # every residue, which suffices since all updates are linear.
        if used + len(steps) <= width:
            for c in steps:
                x += x >> (c*width)
            used += len(steps)
        else:
            for c in steps:
                if used == width:
                    if not x & TOP_BYTE[size-1]:
                        used -= 8
                    elif size < 5:
                        data = x.to_bytes((n+1)*size, 'little')
                        out = bytearray((n+1)*(size+1))
                        for i in range(size):
                            out[i::size+1] = data[i::size]
                        x = int.from_bytes(out, 'little')
                        size += 1
                        width += 8
                    elif not x & TOP_FOUR:
                        used -= 4
                    else:
                        x = reduce_fields(x)
                        used = 31
                x += x >> (c*width)
                used += 1
        if last:
            mask = (1 << width) - 1
            result = x & mask
            for c in singles:
                result += (x >> (c*width)) & mask
            return result % MOD
        odd = [c for c in odd if c <= half]
        if even:
            odd.extend(c for c in even if c & 1)
            even = [c >> 1 for c in even if not c & 1]
        if not odd and not even:
            break
        # Select even unpaid amounts starting at ceil(gap/2) in the new
        # coordinates. We can widen for the next round in the same copy.
        data = x.to_bytes((n+1-gap)*size, 'little')
        new = size + (size < 5 and (half <= FINISH or used+len(odd) > width))
        start = (gap & 1) * size
        gap = (gap+1) >> 1
        if new == 1:
            out = data[start::2]
        else:
            out = bytearray((half+1-gap)*new)
            for i in range(size):
                out[i::new] = data[start+i::2*size]
        x = int.from_bytes(out, 'little')
        n, size, width = half, new, 8*new
    return 0 if gap else (x & ((1 << width)-1)) % MOD


def main():
    folder = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    destination = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name, = os.listdir(folder)
    with open(os.path.join(folder, name), 'rb') as src:
        rows = iter(src.read().splitlines())
    answers = []
    for _ in range(int(next(rows))):
        n = int(next(rows).split()[1])
        coins = list(map(int, next(rows).split()))
        answers.append(str(count(n, coins)))
    with open(os.path.join(destination, name[:-3]+'.out'), 'w') as dst:
        dst.write('\n'.join(answers)+'\n')


if __name__ == '__main__':
    main()
