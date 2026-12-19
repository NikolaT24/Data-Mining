import sys
import os
import time

def best_values(capacity, weights, values):
    """Yield the optimal value after each 0/1 item."""
    capacity = min(capacity, sum(w for w in weights if w <= capacity))
    if capacity <= 1_000_000:
        dp = [0] * (capacity + 1)
        for w, v in zip(weights, values):
            for c in range(capacity, w - 1, -1):
                dp[c] = max(dp[c], dp[c - w] + v)
            yield dp[capacity]
        return

    # Large weight units may make the dense table impossible to allocate.
    # Extend the previous frontier once per item. A heavier state with no
    # better value can never improve any subsequent result.
    frontier = {0: 0}
    for w, v in zip(weights, values):
        candidates = frontier.copy()
        for used, score in frontier.items():
            total = used + w
            if total <= capacity:
                candidates[total] = max(candidates.get(total, 0), score + v)
        frontier = {}
        best = -1
        for used, score in sorted(candidates.items()):
            if score > best:
                frontier[used] = score
                best = score
        yield best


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

    snapshots = [] if n else [0]
    snap_points = set([0] + [n * i // 9 for i in range(1, 9)] + [n - 1])
    for i, best in enumerate(best_values(capacity, weights, values)):
        if i in snap_points:
            snapshots.append(best)

    if os.getenv("FMI_TIME_ONLY") == "1":
        ms = int((time.time() - start) * 1000)
        print(f"# TIMES_MS: alg={ms}")
        return

    while len(snapshots) < 10:
        snapshots.append(snapshots[-1])

    for val in snapshots:
        print(val)

    print()
    print(snapshots[-1])


if __name__ == "__main__":
    main()
