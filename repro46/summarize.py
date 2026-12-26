"""Summarize requests.csv. Time is relative to dispatch of each measured batch."""
import csv, statistics as st
from collections import defaultdict
data=defaultdict(list)
for r in csv.DictReader(open("requests.csv")):
    data[r["case"],r["group"],r["run"]].append(r)
for case in ["32","cold128"]:
    print(case)
    if case=="32":
        print("group run  tok/s   mean_TTFT_ms  TPOT_ms   E2E_s    AR%   end_s   last_id  verifies  same_as_A")
    else:
        print("group run  tok/s   long_TTFT_s   gap0_s  gap1-7_s  done0  done1-7  short_end   end_s  last_id")
    for (key,group,run),rows in sorted(data.items(),key=lambda x: (["A1","C1","R1","D1","D2","D3"].index(x[0][1]),x[0][2])):
        if key!=case: continue
        ref={r["request"]:r["output_sha256"] for r in data.get((key,"A1",run),[])}
        same=sum(ref.get(r["request"])==r["output_sha256"] for r in rows)
        assert len(rows)==(32 if key=="32" else 33)
        last=max(rows,key=lambda r:float(r["finish_s"]))
        end=float(last["finish_s"])-min(float(r["start_s"]) for r in rows)
        speed=sum(int(r["out"]) for r in rows)/end
        def avg(fn):return st.mean(map(fn,rows))
        print(f"{group:5} {run:2} {speed:7.2f}",end=" ")
        if case=="32":
            tt=avg(lambda r:float(r["first_s"])-float(r["start_s"]))
            tp=avg(lambda r:(float(r["finish_s"])-float(r["first_s"]))/(int(r["out"])-1))
            e=avg(lambda r:float(r["finish_s"])-float(r["start_s"]))
            ar=sum(int(r["correct"]) for r in rows)/sum(int(r["proposed"]) for r in rows)
            print(f'{tt*1e3:10.2f} {tp*1e3:10.2f} {e:7.2f} {ar*100:6.2f} {end:7.2f} {last["request"]:>7} {last["verifies"]:>8} {same:>9}')
        else:
            long=next(r for r in rows if r["request"]=="long")
            first=float(long["first_s"])
            short=[r for r in rows if r is not long]
            def gap(local):
                return max(float(r["max_gap_s"]) for r in short if (r["rank"]=="0")==local)
            def done(local):
                return sum(float(r["finish_s"])<first for r in short if (r["rank"]=="0")==local)
            stop=max(float(r["finish_s"]) for r in short)-min(float(r["start_s"]) for r in rows)
            print(f'{first-float(long["start_s"]):10.2f} {gap(True):10.3f} {gap(False):9.3f} {done(True):6} {done(False):7} {stop:10.3f} {end:9.3f} {last["request"]:>6}')
