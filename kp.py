import sys
import os
import time

def main():
    start = time.time()

    data = sys.stdin.read().split()
    if not data:
        return

    try:
        capacity, n, *items = map(int, data)
    except ValueError:
        sys.exit("Expected integer capacity, item count and weight/value pairs")
    if capacity < 0 or n < 0 or len(items) != 2 * n:
        sys.exit("Expected nonnegative capacity and a weight/value pair for every item")
    weights, values = items[::2], items[1::2]
    if any(weight < 0 for weight in weights):
        sys.exit("Item weights must be nonnegative")

    if os.getenv("FMI_TIME_ONLY") == "1":
        dp = [0] * (capacity + 1)
        for i in range(n):
            w = weights[i]
            v = values[i]
            for c in range(capacity, w - 1, -1):
                dp[c] = max(dp[c], dp[c - w] + v)

        ms = int((time.time() - start) * 1000)
        print(f"# TIMES_MS: alg={ms}")
        return

    dp = [0] * (capacity + 1)
    snapshots = [] if n else [0]
    snap_points = set([0] + [n * i // 9 for i in range(1, 9)] + [n - 1])

    for i in range(n):
        w = weights[i]
        v = values[i]
        for c in range(capacity, w - 1, -1):
            dp[c] = max(dp[c], dp[c - w] + v)

        if i in snap_points:
            snapshots.append(max(dp))

    while len(snapshots) < 10:
        snapshots.append(snapshots[-1])

    for val in snapshots:
        print(val)

    print()
    print(snapshots[-1])


if __name__ == "__main__":
    main()
