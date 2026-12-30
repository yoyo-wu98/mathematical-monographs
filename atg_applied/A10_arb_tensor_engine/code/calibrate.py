"""Optional offline aggregate extractor. Supply two public-depth captures in order."""
import gzip
import json
import sys
from decimal import Decimal as D


def summary(path, first):
    sides = [{}, {}]
    ts, spreads, sizes, gaps = [], [], [], []
    crossed = 0
    # Count matching items, in wire order; simultaneous items have zero gap.
    with gzip.open(path, 'rt') as src:
        for line in src:
            rec = json.loads(line, parse_float=D)
            msg = rec['payload']
            if first:
                if msg.get('topic') != 'orderbook.50.BTCUSDT':
                    continue
                batch = [[msg['data'][k] for k in ('b', 'a')]]
            else:
                if msg.get('channel') != 'book':
                    continue
                batch = [[[(x['price'], x['qty']) for x in data[k]]
                          for k in ('bids', 'asks')]
                         for data in msg['data'] if data['symbol'] == 'BTC/USD']
            for changes in batch:
                if msg['type'] == 'snapshot':
                    sides = [{}, {}]
                elif not ts:
                    raise ValueError('missing initial snapshot')
                for side, updates in zip(sides, changes):
                    for p, q in updates:
                        if D(q):
                            side[D(p)] = D(q)
                        else:
                            side.pop(D(p), None)
                t = rec['mono_ns']
                if ts and t < ts[-1]:
                    raise ValueError('unordered')
                ts.append(t)
                if not all(sides) or min(sides[1]) <= max(sides[0]):
                    crossed += 1
                    continue
                b, a = max(sides[0]), min(sides[1])
                spreads.append(2_000_000*(a-b)/(a+b))
                sizes.extend([sides[0][b], sides[1][a]])
    if not spreads or len(ts)<2:
        raise ValueError('need a valid book and at least two eligible items')
    gaps = [(v-u)/1_000_000 for u,v in zip(ts, ts[1:])]
    def quant(seq):
        a = sorted(seq)
        return [round(float(a[(len(a)-1)*p//100]), 6) for p in (10,50,90)]
    return dict(messages=len(ts), span_ms=round((ts[-1]-ts[0])/1e6, 3),
                invalid=crossed, spread_ppm=quant(spreads), top_qty=quant(sizes),
                interarrival_ms=quant(gaps))


if __name__ == '__main__':
    print(json.dumps([summary(sys.argv[1], True), summary(sys.argv[2], False)]))
