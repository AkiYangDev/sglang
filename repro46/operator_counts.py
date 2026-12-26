import csv
from collections import Counter
rows=list(csv.DictReader(open('operators.csv')))
print("rank    P    D    Normal D/C    LowLatency D/C   last Normal end (ms)   first LowLatency start (ms)")
for rank in range(8):
    r=[x for x in rows if int(x['rank'])==rank]
    n=Counter(x['operator'] for x in r)
    last=max(float(x['start_us'])+float(x['duration_us']) for x in r if x['operator'].endswith('Normal'))
    first=min(float(x['start_us']) for x in r if 'LowLatency' in x['operator'])
    assert first>last
    print(f"{rank:4} {r[0]['prefill']:>4} {r[0]['decode']:>4}      {n['CamMoeDispatchNormal']}/{n['CamMoeCombineNormal']}             {n['MoeLowLatencyDispatchV2']}/{n['MoeLowLatencyCombineV2']}             {last/1000:9.3f}                   {first/1000:9.3f}")
