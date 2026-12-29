
import base64
import html
import json
from pathlib import Path

ink = "#202c39"
muted = "#485c6b"
cool = "#20658a"
orange = "#ad4217"
rule = "#acbbc8"


def text(x, y, s, size=24, color=ink, anchor="middle", w=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}" fill="{color}">{html.escape(str(s))}</text>'


def path(d, c=rule, width=2):
    return f'<path d="{d}" stroke="{c}" stroke-width="{width}" fill="none"/>'


def rect(x, y, w, h, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'


def frame(x, y, w, h, c=rule, width=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{c}" stroke-width="{width}"/>'


def store(n, h, s):
    Path("plates").mkdir(exist_ok=True)
    Path("plates/" + n + ".svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="800" height="{h}" font-family="Microsoft YaHei, sans-serif">'
        + rect(0, 0, 800, h, "white")
        + s
        + "</svg>",
        encoding="utf8",
    )


def down(x,a,b,c=muted):
    return path(f"M{x} {a} V{b} m-7 -9 l7 9 7 -9",c,2.4)


def grid(x,y,rows,cols,step,filled,tone):
    return ''.join(rect(x+j*step,y+i*step,step-1,step-1,tone if filled(i,j) else '#e3e7e9')
                   for i in range(rows) for j in range(cols))


s = text(248,40,'图片　640 × 320',27,ink,w=600)+text(635,40,'问题和对话模板',26,ink,w=600)
s += path('M30 60 H467 M505 60 H770')
for i,(label,info) in enumerate([('切块与线性投影','1,540 行，每行 1,024 维'),('ViT　32 层','图块之间交换信息'),('Aligner　每 3 × 3 一组','190 行，每行 5,120 维'),('插入起止和换行向量','共 202 行')]):
    y=106+i*112
    s+=text(248,y,label,27,cool,w=600)+text(248,y+35,info,24)
    s+=down(248,y+45,y+80,cool)
s+=text(635,106,'分词',27,orange,w=600)+text(635,142,'得到文字编号',23)+down(635,158,408,orange)
s+=text(635,442,'查词嵌入表',26,orange,w=600)+text(635,477,'每行 5,120 维',24)+down(635,487,522,orange)
s+=text(400,559,'按提示词顺序放入同一条序列',26,ink,w=600)
for x,w,c,label in [(54,107,orange,'前文'),(165,392,cool,'图像段'),(561,184,orange,'问题等')]:
    s+=rect(x,579,w,48,c)+text(x+w/2,612,label,25,'white')
s+=down(400,634,670)+text(400,705,'40 层语言主干　→　预测下一个词元',28,ink,w=600)
store('overview',736,s)


cases=json.loads(Path('results.json').read_text())['cases']
s=text(400,38,'ViT 输出 28 行 × 55 列，右边和下边补零',27,ink,w=600)
s+=grid(58,72,30,57,12,lambda i,j:i<28 and j<55,'#87bdd2')
for i,j,c in [(0,0,cool),(27,54,orange)]:
    s+=frame(57+12*j,71+12*i,37,37,c,4)
s+=path("M56 87 H27 V474 H198 V492",cool)+path("M745 412 H771 V474 H599 V492",orange)
for j,which in enumerate(['first','last']):
    x=51+j*401
    tone=[cool,orange][j]
    s+=text(x+147,524,['左上角的一组','右下角的一组'][j],26,tone,w=600)
    for k,num in enumerate(cases[0][which]):
        cx=x+98*(k%3)
        cy=546+54*(k//3)
        s+=rect(cx,cy,95,51,'#dfedf3' if num else '#ebedf0')+text(cx+47,cy+35,num,25,tone if num else muted)
s+=text(400,757,'格内是图块编号，0 表示补入的全零向量。',24,muted)
store('corner',787,s)


s=''
for i in range(2):
    x=[44,508][i]
    m,n=cases[i]['cells']
    y=[166,75][i]
    s+=text([239,618][i],42,['横图　640 × 320','竖图　320 × 640'][i],26,ink,w=600)
    s+=grid(x,y,m,n,20,lambda *_:True,cool)
    for r in range(m):s+=rect(x+n*20+4,y+20*r,15,19,orange)
    s+=text([239,618][i],502,f'{m} × {n} ＋ {m} ＋ 2',26)
    s+=text([239,618][i],546,f'{cases[i]["length"]} 个位置',28,ink,w=600)
s+=path('M31 571 H769')+rect(51,604,22,22,cool)+text(86,625,'内容',24,ink,'start')+rect(206,604,19,22,orange)+text(240,625,'换行',24,ink,'start')+text(732,625,'起止各占一个位置，图中省略',23,muted,'end')
store('turn',657,s)


s=text(400,45,'同一组原始分数，选两名专家',28,ink,w=600)
for j,(name,col) in enumerate([('文字位置',cool),('图像位置',orange)]):
    x=j*390+10
    s+=text(x+195,104,name,27,col,w=600)
    for i,n in enumerate('ABC'):
        y=159+i*76
        s+=text(x+33,y,n,25)
        s+=rect(x+62,y-23,[202,180,157][i],25,col if i in ([0,1],[0,2])[j] else '#ced6dc')
        if i==2 and j:s+=frame(x+221,y-22,65,23,orange,2)
        s+=text(x+362,y,('1.0' if i==2 and j else ['0.9','0.8','0.7'][i]),24,ink,'end')
    s+=text(x+195,374,['选中 A、B','选中 C、A'][j],27,col,w=600)
s+=path('M400 80 V405 M30 410 H770')+text(400,453,'右图空心部分是给 C 的 0.3 修正值。',24)+text(400,492,'计算混合权重时，C 仍取 0.7。',24)
store('experts',520,s)

import math
data=json.loads(Path('vision.json').read_text())['records']
s=text(400,42,'同一位置，两张图的向量相差多少',28,ink,w=600)
for j,(name,title) in enumerate([('embed','切块并投影后'),('attention_1','第一层注意力更新后')]):
    x=35+j*395
    s+=text(x+165,102,title,26,cool,w=600)
    row=data[name]
    lo,hi=min(math.log(r) for r in row['rms'] if r),math.log(row["maximum"])
    for k,r in enumerate(row['rms']):
        col='#e1e6ea' if r==0 else f'hsl(201,59%,{84-57*(math.log(r)-lo)/(hi-lo) if hi>lo else 35}%)'
        s+=rect(x+(k%55)*6,133+(k//55)*6,5.7,5.7,col)
    s+=frame(x-3,130,12,12,orange,2)+frame(x+321,292,12,12,orange,2)
    s+=text(x+165,348,['1 个位置有变化','1,540 个位置都有变化'][j],24,ink,w=600)
    s+=text(x+165,391,['右下角　0','右下角　0.0000396'][j],24)
s+=path('M28 414 H771')
s+=text(400,458,'每格对应一个图块。灰色为零，蓝色表示有差异。',23,muted)
s+=text(400,499,'各图独立取对数着色，深浅只在同一幅图内比较。',23,muted)
store('measured',528,s)
