import csv,sys
from statistics import mean
rows=list(csv.DictReader(open("steps.csv")))
def delta(x,a,b):
    return float(x[b])-float(x[a]) if x[a] and x[b] else 0.
def show(x,a,b):
    return f"{delta(x,a,b):.3f}" if x[a] and x[b] else "-"
print("  step rank    prefill   decode   graph     P_ms    draft_ms   verify_ms    end_ms")
for r in rows:
    if r["group"]=="E1" and int(r["step"]) in (419,427,445) and int(r["rank"])<2:
        print(f'{r["step"]:>6} {r["rank"]:>4} {r["prefill"] or "-":>10} {r["decode"]:>7} {r["graph"]:>7} {float(r["p"]):9.3f} {show(r,"draft0","draft1"):>10} {show(r,"verify0","verify1"):>11} {float(r["end"]):10.3f}')
print("group  global_split  graph/rank  P_phase_s  D_phase_s   draft_s   verify_s   pure_D_steps")
for tag in ["E1","F1"]:
    rank=[[x for x in rows if x["group"]==tag and int(x['rank'])==i] for i in range(8)]
    m=[[x for x in g if x["p"]] for g in rank]
    assert len({len(g) for g in m})==1
    def total(fn):return mean(sum(fn(x) for x in g) for g in m)/1000
    d=sum(not any(x['prefill'] or x['p'] for x in batch) for batch in zip(*rank))
    print(f'{tag:4} {len(m[0]):10} {sum(int(x["graph"]) for x in m[0]):11} {total(lambda x:float(x["p"])):11.3f} {total(lambda x:delta(x,"p","d")):10.3f} {total(lambda x:delta(x,"draft0","draft1")):9.3f} {total(lambda x:delta(x,"verify0","verify1")):10.3f} {d:12}')
