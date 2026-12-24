"""Generate exact peak and residency witnesses from raw dimensions, before running C++."""

from itertools import product
import subprocess
import sys


def extent(unit, count, layers, strides):
    return sum(unit * (1 + (count * stride - 1) // unit)
               for _ in range(layers) for stride in strides if stride)


def oracle(rows, layers, first, last, unit, k, v, aux, table, variant):
    if variant == 0:
        last = first
    if variant == 2:
        rows += 1
    extra = 2 * unit if variant == 3 else 0
    encoder = layers * (k + v + 2 * aux)
    host = encoder + (k + v) * last
    fixed = ((encoder + 63) & -64) + rows * (k + 1)
    workspace = ((rows * (aux + 4 * v) + 255) & -256) + 1
    strides = k, v, aux, table
    initial = extent(unit, first, layers, strides)
    later = extent(unit, last, layers, strides)
    prepared = fixed + workspace + initial
    serving = fixed + workspace + later
    peak = max(fixed + 4 * (k + 2 * v), serving + aux + 11)
    if extra:
        peak = max(peak, prepared + extra + 2 * unit + 1, serving + extra + aux + 1)
    return fixed, workspace, initial, later, host, peak, prepared + extra


def coordinates(boundaries):
    values = {x + offset for x in boundaries for offset in (-1, 0, 1)}
    while len(values) < 12:
        values.add(max(values) + 1)
    assert len(values) == 12
    return sorted(values)


def records():
    for uma, unit, layers, shape, first, gap, rows in product(
            (0, 1), (16, 64, 128, 4096), (1, 3, 7, 19), range(8), (1, 3, 8, 16), (1, 9), (1, 3)):
        raw = (rows, layers, first, first + gap, unit, 31 + 19 * shape, 127 - 11 * shape,
               7 * shape if shape % 3 else 0, 23 if shape & 1 else 0)
        expected = [oracle(*raw, variant) for variant in range(4)]
        device = coordinates(row[5] for row in expected)
        host = coordinates(row[4] + uma * row[5] for row in expected)
        fields = [uma, *raw, *(value for row in expected for value in row), *device, *host]
        yield " ".join(map(str, fields))


if __name__ == "__main__":
    matrix = list(records())
    assert len(set(matrix)) == len(matrix) == 4096
    subprocess.run([sys.argv[1], "--matrix"], input="\n".join(matrix), text=True, check=True)
