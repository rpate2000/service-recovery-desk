"""Reproducible synthetic close/re-contact study (one row per closed ticket)."""
import json, argparse, math
from pathlib import Path
from collections import Counter
import numpy as np

SEED = 20261221
CHANNELS = ['Phone', 'Chat', 'Email']
WINDOWS = [3, 7, 14]
SOURCES = ['All', *CHANNELS]
BUCKETS = ['Fast (≤24h)', 'Standard (>24h)']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rows',type=int,default=6_000_000)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('decisions.json'))
    args=p.parse_args()
    if args.rows<1: p.error('--rows must be positive')
    rng=np.random.default_rng(SEED)
    agg=Counter()
    examples=[]
    checked=0
    for start in range(0,args.rows,100_000):
        ids=np.arange(start,min(start+100_000,args.rows))
        n=len(ids)
        channel=rng.choice(3,n,p=[.45,.40,.15])
        day=rng.integers(0,90,n)
        complex_=rng.random(n)<np.take([.28,.19,.43],channel)
        fast=rng.random(n)<np.take([.59,.80,.42],channel)-.19*complex_
        hours=np.where(fast,rng.integers(1,25,n),rng.integers(25,97,n))
        prob=np.take([.13,.17,.09],channel)+.14*complex_+.042*fast
        # Independent model draws, followed by observation censoring at end of day 89.
        event=rng.random(n)<prob
        delay=np.maximum(1,np.ceil(rng.exponential(4.7,n))).astype(int)
        follow=89-day
        seen=event&(delay<=follow)
        ix=(1-fast.astype(int))
        for w in WINDOWS:
            # Complete cohort denominator chosen without conditioning on outcome.
            eligible=follow>=w
            hit=event&(delay<=w)&eligible
            code=2*channel+ix
            expected=np.zeros((3,2,3),dtype=np.int64)
            for z,mask in enumerate([np.ones(n,dtype=bool),eligible,hit]):
                expected[:,:,z]=np.bincount(code[mask],minlength=6).reshape(3,2)
            assert expected[:,:,0].sum()==n
            assert np.all(expected[:,:,2]<=expected[:,:,1]) and np.all(expected[:,:,1]<=expected[:,:,0])
            for ch in range(3):
                for b in range(2):
                    for z in range(3):
                        agg[(ch,b,w,z)]+=int(expected[ch,b,z])
            if start==0:
                # A row-wise reference independent of the bincount grouping path.
                k=min(4096,n)
                reference=Counter((int(ch),int(bucket),z) for ch,bucket,d,f,e in zip(channel[:k],ix[:k],delay[:k],follow[:k],event[:k])
                    for z,keep in enumerate([True,int(f)>=w,int(f)>=w and bool(e) and int(d)<=w]) if keep)
                for z,mask in enumerate([np.ones(k,dtype=bool),eligible[:k],hit[:k]]):
                    counts=np.bincount(code[:k][mask],minlength=6)
                    assert all(reference[(i//2,i%2,z)]==int(v) for i,v in enumerate(counts))
                checked+=k
        if start==0:
            for i in range(min(12,n)):
                examples.append(dict(ticket_id=f'SR-{int(ids[i])+1:07d}',channel=CHANNELS[int(channel[i])],closure_hours=int(hours[i]),
                    close_day=int(day[i])+1,follow_up_days=int(follow[i]),observed_repeat_day=int(delay[i]) if seen[i] else None))
    out=[]
    for channel in SOURCES:
        channels=range(3) if channel=='All' else [CHANNELS.index(channel)]
        for w in WINDOWS:
            buckets=[]
            for b, label in enumerate(BUCKETS):
                total,eligible,repeats=(sum(agg[(ch,b,w,z)] for ch in channels) for z in range(3))
                buckets.append(dict(cohort=label,total=total,eligible=eligible,censored=total-eligible,repeats=repeats,
                    rate_pct=repeats*100/eligible if eligible else None))
            f,s=(b['rate_pct'] for b in buckets)
            out.append(dict(channel=channel,window_days=w,buckets=buckets,gap_pp=f-s if f is not None and s is not None else None))
    assert all(sum(b['total'] for b in s['buckets'])==args.rows for s in out if s['channel']=='All')
    for c in SOURCES:
        a=[s for s in out if s['channel']==c]
        for i in range(2):
            assert all(x['eligible']>=y['eligible'] for x,y in zip(a[i]['buckets'],a[i+1]['buckets']))
    args.output.write_text(json.dumps(dict(schema_version=1,seed=SEED,rows=args.rows,scenarios=out,examples=examples,
        verification=dict(rowwise_window_checks=checked,scenarios=len(out),checks='counts, bounds, censoring monotonicity and independent reference')),indent=2)+'\n')
    print(json.dumps(next(s for s in out if s['channel']=='All' and s['window_days']==7),indent=2))
if __name__=='__main__': main()
