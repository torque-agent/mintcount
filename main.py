"""Count unordered payments by extracting one generating function coefficient."""
import os
from math import gcd

MOD = 1_000_000_007
MAX_FIELDS = 10_001
FINISH = 100

# All masked tables have at most n+1 lanes. Nonnegative integer AND
# only scans up to the shorter operand, so short tables share the masks.
EVENS = [int.from_bytes((b'\xff'*i + bytes(i))*5001, 'little') for i in range(3)]
TOP4 = [int.from_bytes((bytes(i) + b'\xf0')*MAX_FIELDS, 'little') for i in range(5)]
TOP2 = [int.from_bytes((bytes(i) + b'\xc0')*MAX_FIELDS, 'little') for i in range(4)]
HIGH = int.from_bytes(b'\0\0\0\xf8\xff'*MAX_FIELDS, 'little')
LOW = int.from_bytes(b'\xff\x07\0\0\0'*MAX_FIELDS, 'little')


def reduce_fields(x):
    # In each 40-bit lane a, let h be a rounded down to a multiple of
    # 2**27. For B = 2**40, floor(B/MOD) = 1099. The product h*1099
    # occupies bits 27..50, so adjacent products do not overlap.
    # q = floor(h*1099/B) <= a/MOD. The three roundings lose less
    # than 2**27/MOD + 1 + 1. Thus 0 <= a-q*MOD < 2**31.
    scaled = (x & HIGH) * 1099
    return x - (((scaled >> 40) & LOW) * MOD)


def large_coins(n, coins):
    # A payment contains at most two coins strictly above n/3. Pack
    # all singletons above half at once. For each smaller c, y then
    # includes all partners >= c, so z counts each pair once, even c+c.
    i = len(coins)
    half, third = n//2, n//3
    data = bytearray(half+1)
    while i and coins[i-1] > half:
        i -= 1
        data[n-coins[i]] = 1
    y = int.from_bytes(data, 'little')
    z = 0
    while i and coins[i-1] > third:
        i -= 1
        c = coins[i]
        y += 1 << ((n-c)*8)
        z += y >> (8*c)
    # At a fixed sum each of m distinct coins has at most one partner,
    # with at most one self-pair. Add one for a possible singleton.
    bound = 1 + (len(coins)-i+1)//2
    return (1 << (8*n)) + y + z, bound.bit_length(), coins[:i]


def count(n, coins):
    if not n:
        return 1
    coins = sorted([c for c in coins if c <= n])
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
        # gcd(a,b) = 1, so the count of b is fixed modulo a.
        a, b = coins
        first = 0 if a == 1 else n * pow(b, -1, a) % a
        return (n // b - first) // a + 1

    # Lane j counts ways with gap+j left to pay. Initially the table
    # can omit all n empty low lanes. The large-coin shortcut instead
    # constructs the full table in one-byte lanes (k <= 100).
    if coins[-1] > n//3 and len(set(coins)) == k:
        x, used, coins = large_coins(n, coins)
        if not coins:
            return x & 255
        if len(coins) == 1:
            return sum(x.to_bytes(n+1, 'little')[::coins[0]])
        gap = 0
        size = 1
        odd = [c for c in coins if c & 1]
    else:
        odd = [c for c in coins if c & 1]
        size = min(3, max(1, (len(odd)-3)//8))
        gap = n
        x = used = 1
    # Split each odd c using 1/(1-t**c) = (1+t**c)/(1-t**(2*c)).
    # After these binary choices, all remaining coins are even. Store
    # the ones already even at half value, ready for the next round.
    even = [c >> 1 for c in coins if not c & 1]
    width = 8*size
    while True:
        half = n >> 1
        last = n <= FINISH
        if last:
            # Finish in one round. At most one binary digit above half
            # can be used, so leave those digits for individual lookups.
            steps = []
            singles = []
            for c in odd + [2*v for v in even]:
                while c <= half:
                    steps.append(c)
                    c *= 2
                if c <= n:
                    singles.append(c)
            if gap:
                x <<= gap*width
                gap = 0
        else:
            steps = odd
        # Smallest first keeps a growing table short. Once aligned,
        # large steps first delay growth of the low lanes.
        steps.sort(reverse=not gap)
        for c in steps:
            # Each addition needs at most one more bit per lane. Test
            # for headroom, widen or reduce BEFORE a carry is possible.
            # Width predictions affect cost only, never this invariant.
            if used == width:
                if not x & TOP4[size-1]:
                    used -= 4
                elif size == 5:
                    x = reduce_fields(x)
                    used = 31
                elif not x & TOP2[size-1]:
                    used -= 2
                else:
                    data = bytearray(x.to_bytes((n+1-gap)*size, 'little'))
                    out = bytearray((n+1-gap)*(size+1))
                    for i in range(size):
                        out[i::size+1] = data[i::size]
                    x = int.from_bytes(out, 'little')
                    size += 1
                    width += 8
            if gap:
                # Move the origin down by c. The unshifted copy takes
                # c. Drop negative unpaid amounts before any mask.
                x += x << (c*width)
                gap -= c
                if gap < 0:
                    x >>= -gap*width
                    gap = 0
            else:
                x += x >> (c*width)
            used += 1
        if last:
            mask = (1 << width) - 1
            result = x & mask
            for c in singles:
                result += (x >> (c*width)) & mask
            return result % MOD

        # Select even unpaid amounts and halve. Equal denominations
        # produced by halving must remain separate factors.
        odd = [c for c in odd if c <= half]
        if even:
            odd += [c for c in even if c & 1]
            even = [c >> 1 for c in even if not c & 1]
        if not odd and not even:
            return 0 if gap else (x & ((1 << width)-1)) % MOD
        grow = used + len(odd)//2 > width
        if size <= 2 and grow:
            # Discarded lanes become the high halves of wider lanes.
            if gap & 1:
                x >>= width
            x &= EVENS[size]
            size *= 2
            gap = (gap+1) >> 1
        else:
            data = bytearray(x.to_bytes((n+1-gap)*size, 'little'))
            # For long rounds skip intermediate copies. Otherwise
            # reserve one more byte only if growth looks likely.
            new = 5 if used + len(odd) >= 50 else min(5, size + grow)
            start = (gap & 1) * size
            gap = (gap+1) >> 1
            if new == 1:
                out = data[start::2]
            else:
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
