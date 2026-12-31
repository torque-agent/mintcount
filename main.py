"""Count unordered payments with binary factors and parity projections."""
import os
from math import gcd

MOD = 1_000_000_007
FINISH = 160
LANES = 10_001

# A mask covers amounts 0..10000. AND on nonnegative integers stops
# at the shorter operand, so short tables can share the same masks.
EVENS = [int.from_bytes((b'\xff'*i + bytes(i))*5001, 'little') for i in range(3)]
TOP4 = [int.from_bytes((bytes(i) + b'\xf0')*LANES, 'little') for i in range(5)]
TOP2 = [int.from_bytes((bytes(i) + b'\xc0')*LANES, 'little') for i in range(4)]
HIGH = int.from_bytes(b'\0\0\0\xf8\xff'*LANES, 'little')
LOW = int.from_bytes(b'\xff\x07\0\0\0'*LANES, 'little')


def reduce_fields(x):
    # B = 2**40, M = MOD, r = floor(B/M) = 1099. Round each lane a
    # down to a multiple h of 2**27, then take q = floor(h*r/B).
    # q <= a/M and a/M - q < 2**27/M + 1 + 1 (rounding h, r, q).
    # Thus 0 <= a-q*M < 2**27 + 2*M < 2**31, with no borrow.
    # h*r uses only bits 27..50 relative to its own lane. The top 11
    # bits land in the cleared low bits of the next lane without overlap.
    # Shift them back together and mask to obtain all the quotients.
    scaled = (x & HIGH) * 1099
    return x - (((scaled >> 40) & LOW) * MOD)


def count(n, coins):
    if not n:
        return 1
    if coins[-1] > n:
        coins = [c for c in coins if c <= n]
    k = len(coins)
    if k < 2:
        return int(k and n % coins[0] == 0)
    if coins[0] > 1:
        d = gcd(*coins)
        if n % d:
            return 0
        if d > 1:
            n //= d
            coins = [c//d for c in coins]
    if k == 2:
        # After normalization the count of b is fixed modulo a.
        a, b = coins
        first = 0 if a == 1 else n * pow(b, -1, a) % a
        return (n // b - first) // a + 1

    # Lane j counts ways with gap+j left to pay. A shift and add gives
    # the choice to take a binary factor (1+t**c) or skip it.
    gap = taken = 0
    if k >= 10 and coins[-1] > n//2:
        # At most two coins strictly above n/3 can occur. Visit them
        # largest first. y counts singletons, z counts pairs with c as
        # the smaller coin, including (c,c). Each pair enters once.
        # For a fixed sum the partners are unique, so m distinct coins
        # give at most ceil(m/2) pairs (at most one self-pair). Including
        # a singleton gives at most 51 in any lane. Eight bits suffice.
        size, width = 1, 8
        i = k
        y = z = 0
        half, third = n//2, n//3
        while i and coins[i-1] > half:
            i -= 1
            y += 1 << ((n-coins[i])*8)
        while i and coins[i-1] > third:
            i -= 1
            c = coins[i]
            y += 1 << ((n-c)*8)
            z += y >> (c*8)
        x = (1 << (n*8)) + y + z
        used = (1 + (k-i+1)//2).bit_length()
        coins = coins[:i]
        odd = [c for c in coins if c & 1]
    else:
        odd = [c for c in coins if c & 1]
        size = min(5, max(1, (len(odd)-3)//8))
        width = 8*size
        # Grow from the low end, omitting the gap of empty lanes. Any
        # three distinct odd coins have distinct subset sums by parity
        # and positivity. With m factors each lane is <= 2**max(0,m-3),
        # strictly below 2**width for m <= width+2. Trim before masking.
        x = 1
        gap = n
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
    even = [c >> 1 for c in coins if not c & 1]

    # For each odd c, 1/(1-t**c) = (1+t**c)/(1-t**(2*c)). The
    # remaining denominations are all even, so keep only even unpaid
    # amounts and halve. Coin types that have become equal stay separate.
    while True:
        half = n >> 1
        last = n <= FINISH
        steps = odd[taken:] if taken else odd
        if last:
            # Expand all remaining multiplicities as binary digits. At
            # most one digit above half can be set, so use lookups there.
            if taken or even:
                steps = steps + [2*c for c in odd[:taken] + even]
            singles = []
            factors = []
            for c in steps:
                while c <= half:
                    factors.append(c)
                    c *= 2
                if c <= n:
                    singles.append(c)
            steps = factors
            if gap:
                x <<= gap*width
                gap = 0
        taken = 0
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

        # A full count is bounded by the product of (1+N//c) over all
        # but the first original coin, whose count is fixed by the rest.
        # It can exceed 40 bits. Maintain lane < 2**used instead. Each
        # step at most doubles a lane, projection just selects lanes.
        # Before a possible overflow, check for unused bits, widen or
        # reduce to 31 bits. All later operations preserve congruence.
        if used + len(steps) <= width:
            for c in steps:
                x += x >> (c*width)
            used += len(steps)
        else:
            for c in steps:
                if used == width:
                    if not x & TOP4[size-1]:
                        used -= 4
                    elif size == 5:
                        x = reduce_fields(x)
                        used = 31
                    elif not x & TOP2[size-1]:
                        used -= 2
                    else:
                        data = bytearray(x.to_bytes((n+1)*size, 'little'))
                        out = bytearray((n+1)*(size+1))
                        for i in range(size):
                            out[i::size+1] = data[i::size]
                        x = int.from_bytes(out, 'little')
                        size += 1
                        width += 8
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
            odd += [c for c in even if c & 1]
            even = [c >> 1 for c in even if not c & 1]
        if not odd and not even:
            return 0 if gap else (x & ((1 << width)-1)) % MOD

        if size <= 2:
            # Clear the discarded lanes in place. Each becomes the high
            # half of a wider lane, so no conversion to bytes is needed.
            if gap & 1:
                x >>= width
            x &= EVENS[size]
            size *= 2
            gap = (gap+1) >> 1
        else:
            data = bytearray(x.to_bytes((n+1-gap)*size, 'little'))
            new = size + (size < 5 and (half <= FINISH or used+len(odd) > width))
            start = (gap & 1) * size
            gap = (gap+1) >> 1
            out = bytearray((half+1-gap)*new)
            for i in range(size):
                out[i::new] = data[start+i::2*size]
            x = int.from_bytes(out, 'little')
            size = new
        n, width = half, 8*size


def main():
    folder = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    destination = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name, = os.listdir(folder)
    with open(os.path.join(folder, name), 'rb') as src:
        values = list(map(int, src.read().split()))
    answers = []
    i = 1
    for _ in range(values[0]):
        end = i + 2 + values[i]
        answers.append(str(count(values[i+1], values[i+2:end])))
        i = end
    with open(os.path.join(destination, name[:-3]+'.out'), 'w') as dst:
        dst.write('\n'.join(answers)+'\n')


if __name__ == '__main__':
    main()
