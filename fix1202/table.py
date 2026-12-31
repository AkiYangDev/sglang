import json
from pathlib import Path as P
def make_table():
 rows=json.loads(P('combo55/vsref.json').read_text())
 result=[]
 for row in sorted(rows,key=lambda r:(r['o'],r['c'])):
    def rec(r):
        return f"{r['output_tps' if row['o']==128 else 'input_tps']:,.2f}"
    a,b=row['source'],row['target']
    result.append(f"|{row['c']}|16K/{row['o']}|{rec(a)}|{rec(b)}|{row['pct']:+.2f}%|{sum(v>0 for v in row['paired_pct'])}/{len(row['paired_pct'])}|{a['ttft_ms'][1]:,.1f} → {b['ttft_ms'][1]:,.1f}|{a['e2e_ms'][2]:,.1f} → {b['e2e_ms'][2]:,.1f}|")
 return '\n'.join(result)
if __name__=='__main__': print(make_table())
