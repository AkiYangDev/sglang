import json, pathlib, base64, html
from pathlib import Path
t=json.loads(Path("evidence/vit.json").read_text())
ink="#202c39"; muted="#4f5d75"; cool="#276781"; changed="#a74713";same="#e2e7ea";rule="#9caab5"
def text(x,y,s,size=24,color=ink,anchor="middle",w=400):
 return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}" fill="{color}">{html.escape(str(s))}</text>'
def line(p,arrow=False,c=rule):
 end=' marker-end="url(#end)"' if arrow else ''
 return f'<path d="{p}" stroke="{c}" stroke-width="2" fill="none"{end}/>'
def rect(x,y,w,h,c):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'
def embed(n,x,y,w):
 b=base64.b64encode(Path('evidence/'+n+'.png').read_bytes()).decode()
 return f'<image x="{x}" y="{y}" width="{w}" height="{w}" href="data:image/png;base64,{b}"/>'
def store(n,h,s):
 Path('plates/'+n+'.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="800" height="{h}" font-family="Microsoft YaHei, sans-serif"><defs><marker id="end" viewBox="0 0 8 8" markerWidth="7" markerHeight="7" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="{rule}"/></marker></defs>'+rect(0,0,800,h,'white')+s+'</svg>',encoding='utf8')
# Two input bitmaps, unmodified. Only the 16 x 16 blue patch changes.
s=''
for i,(name,label) in enumerate([("red","原图"),("spot","只改第 528 块")]):
 x=34+i*400
 s+=embed(name,x,72,332)
 s+=text(x+166,39,label,28,w=600)
 s+=f'<rect x="{x}" y="72" width="332" height="332" fill="none" stroke="{rule}" stroke-width="1"/>'
 s+=f'<rect x="{x}" y="72" width="10.375" height="10.375" fill="none" stroke="{ink}" stroke-width="2.4"/>'
 s+=line(f'M{x+12} 77 H{x+32}',False,ink)+text(x+39,90,'0',23,ink,'start')
s+=text(400,456,"黑框 0 是观察点，蓝色小方块是唯一改动。",24,muted)
store("inputs",482,s)
# Layout of a 32 x 32 patch grid and its row indices
s=''
for r in range(32):
 for c in range(32):
  k=r*32+c
  x,y=44+c*11,69+r*11
  s+=rect(x,y,10,10,ink if k==0 else '#0000ff' if k==528 else '#f5a7a7' if k in t['vs_blue']['patch']['changed_ids'] else same)
s+=text(220,43,'每排 32 块，共 32 排',25,w=600)
s+=text(602,43,'排成 1,024 行',25,w=600)
for i,l in enumerate(['0　左上角','1','…','31　第一排末尾','32　第二排开头','…','528　蓝色小块','…','1,023　右下角']):
 y=68+i*40
 if l!='…':s+=rect(462,y,284,36,'#e5eef7' if i==6 else '#f2f4f6')
 s+=text(475,y+27,l,23,'#0000bb' if i==6 else ink,'start')
s+=line('M397 74 H431 V206 H460',True)
s+=line('M226 251 H415 V326 H460',True)
s+=text(400,474,'第 528 块前面有 16 排，当前排又经过了 16 块。',24,muted)
store('grid',500,s)
# Pre-LN residual block
s=text(380,39,'输入  X',29,w=600)+text(594,39,'1,024 行 × 768 列',22,muted)
def add(x,y):
 return f'<circle cx="{x}" cy="{y}" r="19" stroke="{ink}" stroke-width="2.5" fill="white"/>'+line(f'M{x-10} {y}h20 M{x} {y-10}v20',False,ink)
for i in range(2):
 y=60+i*299
 s+=line(f'M380 {y} v43',True)+line(f'M380 {y+11} H88 V{y+217} H354',True)
 s+=f'<circle cx="380" cy="{y+11}" r="4.5" fill="{muted}"/>'
 s+=text(215,y+135,'保留 X' if i==0 else '保留 Y',23,muted)
 s+=text(380,y+79,'LayerNorm',25,w=600)
 s+=line(f'M380 {y+91} v34',True)
 s+=text(380,y+158,'多头注意力' if i==0 else 'MLP',27,cool,w=600)
 s+=text(527,y+158,'汇集各位置的信息' if i==0 else '逐行加工特征',22,muted,'start')
 s+=line(f'M380 {y+167} v25',True)+add(380,y+217)
 s+=line(f'M380 {y+238} v21',True)
 s+=text(380,y+290,'Y' if i==0 else '输出  Z',27,w=600)+text(590,y+290,'1,024 行 × 768 列',22,muted)
store('block',676,s)
# Information path, not attention direction
s=''
for i,l in enumerate(['输入','第一层输出','第二层输出']):
 s+=text(130+270*i,48,l,27,w=600)
for i in range(3):
 x=130+270*i
 for j,num in enumerate([0,17,528]):
  y=112+118*j
  diff=([528] if i==0 else t['blocked'][f'block{i}']['changed_ids'])
  s+=rect(x-65,y-24,130,48,'#f7e3d6' if num in diff else '#e7edf0')
  s+=text(x,y+9,f'块 {num}',24,changed if num in diff else ink,w=600)
s+=line('M196 112 H323',True)+line('M197 339 L325 237',True,changed)+line('M467 219 L595 122',True,changed)
s+=line('M197 320 L317 135',False,rule)
s+=line('M242 213 l29 29 M271 213 l-29 29',False,'#ae2626')
s+=text(400,438,'只画出一种可能的传递路径，箭头沿信息流向。',23,muted)
s+=text(400,479,'深色文字表示该位置的两份向量已经不同。',23,muted)
store('relay',507,s)

