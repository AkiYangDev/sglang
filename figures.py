import json, pathlib, base64, html
from pathlib import Path
t=json.loads(Path("evidence/trace.json").read_text())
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
s=embed('red-circle',159,0,86)+text(202,110,'图片',28,w=600)+text(598,52,'What is the color …',26)+text(598,110,'问题和对话标记',28,w=600)
s+=line('M202 126v36',True)+line('M598 126v36',True)
s+=text(202,198,'视觉编码器',28,cool,w=600)+text(202,233,'1,024 个图块的特征',23,muted)
s+=text(598,198,'分词器',28,cool,w=600)+text(598,233,'文字切成小段，查出编号',23,muted)
for x in (202,598):s+=line(f'M{x} 251v32',True)
s+=text(202,320,'连接器',28,cool,w=600)+text(202,356,'64 行，每行 576 个数',24)
s+=text(598,320,'词嵌入表',28,cool,w=600)+text(598,356,'24 行，每行 576 个数',24)
s+=line('M202 374v37H340v27',True)+line('M598 374v37H460v27',True)
s+=rect(84,450,632,76,'#e7f1f5')+text(400,482,'按消息里的顺序排成一张表',25,w=600)+text(400,514,'前 5 行   ＋   图片 64 行   ＋   后 19 行',23)
s+=line('M400 528v32',True)+text(400,603,'语言模型',30,w=600)+line('M400 620v32',True)+text(400,692,'Red',35,changed,w=600)
store('path',715,s)
s=''
for i,(k,name) in enumerate([('patch','刚切块并编码'),('vision','经过视觉网络'),('image','经过连接器')]):
 n=8 if i==2 else 32
 x=26+264*i;size=220/n
 s+=text(x+110,42,name,25,w=600)
 for j in range(n*n):
  s+=rect(x+(j%n)*size,68+(j//n)*size,size-0.8,size-0.8,changed if j in t["AC"][k] else same)
 s+=text(x+110,333,f'{len(t["AC"][k]):,} / {n*n:,} 行',25)
s+=rect(170,368,22,22,changed)+text(204,389,'至少一个数变了',22,ink,'start')+rect(448,368,22,22,same)+text(482,389,'所有数相同',22,ink,'start')
store("patch",420,s)
s=''
for i,(pair,txt) in enumerate([("AB","同一张红圆图，换一个词"),("AC","同一个问题，红圆换蓝圆")]):
 y=45+i*260
 s+=text(24,y,txt,29,ink,"start",600)
 for j,(k,lab) in enumerate([("input","进模型时"),("block1","第一层后")]):
  y0=y+50+j*69
  s+=text(24,y0+27,lab,24,muted,'start')
  diff=t[pair][k]
  for m in range(88):
   s+=rect(145+6*m,y0,5.4,36,changed if m in diff else same)
  s+=text(775,y0+28,str(len(diff))+' 行',24,ink,'end',600)
 for num in ([73,87] if i==0 else [5,68,87]):
  x=148+6*num
  s+=line(f'M{x} {y+159}v11')+text(x,y+197,num,22)
s+=line("M24 521H776")+rect(38,548,22,22,changed)+text(74,568,'有变化',22,ink,'start')+rect(201,548,22,22,same)+text(237,568,'相同',22,ink,'start')+text(774,568,'一格代表一个输入位置，从 0 开始',22,muted,'end')
store('changes',598,s)
s=''
for j,(col,label) in enumerate([('red','红圆'),('blue','蓝圆')]):
 x=200+400*j;s+=embed(col+'-circle',x-93,0,186)+text(x,217,label,26,w=600)
 s+=text(x,271,'问颜色',25,muted)+text(x,312,'Red' if j==0 else 'Blue',31,ink,w=600)
 s+=text(x,374,'问形状',25,muted)+text(x,416,'Circle',31,ink,w=600)
store('cards',444,s+line('M400 25V428')+line('M38 232H762'))

