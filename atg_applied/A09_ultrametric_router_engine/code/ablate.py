"""Secondary support controls on new contexts; not used to select settings."""
from bench_attention import sample, softmax, UltrametricPrefixAttention, np, D, Q, json, Path, sys
import heapq
import math


def dhondt(masses, k, m):
    # Capped highest averages apportionment, prioritizing W_i/(j_i+1).
    heap = [(-w, i) for i, w in enumerate(masses)]
    heapq.heapify(heap)
    counts = [0]*len(masses)
    for _ in range(k):
        _, i = heapq.heappop(heap)
        counts[i] += 1
        if counts[i] < m:
            heapq.heappush(heap, (-masses[i]/(counts[i]+1), i))
    return counts


def study(seed, kind):
    n, k = 4096, 410
    x, y, qs = sample(seed, n, kind)
    index = UltrametricPrefixAttention(x, values=y)
    rows = []
    for q in qs:
        t = q / math.sqrt(D)
        truth = softmax(x @ t) @ y
        z, p = index(q, None, k, return_plan=True)
        l = p["cut"]
        w, m = p["mass"], n >> l
        errors = []
        for counts in (p["counts"], dhondt(w, k, m), dhondt(np.ones_like(w), k, m)):
            ids = np.concatenate([index.offset[l][:a] + i*m for i, a in enumerate(counts) if a])
            assert len(np.unique(ids)) == k
            est = softmax(x[ids] @ t + np.log(m / np.repeat(counts, counts))) @ y[ids]
            if not errors:
                np.testing.assert_allclose(z, est)
            errors.append(float(np.mean((truth - est)**2)))
        rows.append(errors)
    return dict(kind=kind, seed=seed, errors=rows)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump([study(seed, kind) for seed in range(901,906) for kind in ("hier","flat")],
                  f, allow_nan=False)
        f.write("\n")
