"""Build the self-contained reader for both query positions and all heads."""

import json
from pathlib import Path

t = json.loads(Path("evidence/attention.json").read_text())
rows = {
    q: [
        {
            k: [float(f"{x:.9g}") for x in r[k]]
            for k in ("weight", "effect", "distance", "score")
        }
        for r in t[q]
    ]
    for q in ["0", "528"]
}
s = """<section id="attention">
<style>
#attention{max-width:780px;margin:1.2em auto;padding:16px;border:1px solid #b3c4cf;background:white;color:#162d41;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
#attention *{box-sizing:border-box}#attention h2{font-size:1.22em;margin:.15em 0 .4em;padding:0}
#attention .ctrl{display:flex;gap:12px;flex-wrap:wrap;align-items:center}#attention :is(select,button,input){color:#153448;font:inherit;border:1px solid #9babba;background:#f8fcff;border-radius:4px;padding:3px 8px}
#attention input{width:5.4em}#attention button{cursor:pointer}#attention canvas{display:block;width:100%;height:auto;aspect-ratio:1;touch-action:manipulation;cursor:crosshair}
#attention .plots{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:.9em 0}
#attention .legend{display:flex;align-items:center;gap:7px;font-size:.89em;font-variant-numeric:tabular-nums}
#attention .legend i{flex:1;background:linear-gradient(to right,#0c1c3c,#165686,#12969b,#8fcb88,#ffed69);height:.65em}
#attention .readout{display:grid;grid-template-columns:1fr 1fr;gap:.25em .75em;margin:.7em 0;font-size:.95em;font-variant-numeric:tabular-nums}
#attention p{margin:.55em 0;font-size:.93em}#attention .rank{display:block;font-size:.86em;margin:5px 0}#attention .pair{margin-bottom:.3em}
@media(max-width:580px){#attention{padding:10px;font-size:14px}#attention .plots{gap:8px}#attention .ctrl{gap:6px}#attention .readout{grid-template-columns:auto}#attention .legend{font-size:12px}}
</style>
<h2>同一图块的权重和屏蔽结果</h2>
<p>在任意一张图上点选图块，白框会同步移动。第 0 层，白底红圆。两张图各自从 0 到本图最大值，跨图比较请看数值。</p>
<div class="ctrl"><label>从哪里读 <select id="query"><option value="0">左上角 0</option><option value="528">圆心 528</option></select></label>
<label>头编号 <select id="head"></select></label>
<label>图块 <input type="number" min="0" max="1023" step="1" value="3" id="key"></label></div>
<div class="plots"></div>
<div class="ctrl"><button id="topw">选权重最大处</button><button id="tope">选变化最大处</button></div>
<div class="readout" aria-live="polite"></div>
<p>试着在头 0 和头 3 之间切换，再点上面两个按钮。若有并列，按钮会选中最小编号。屏蔽只作用于选中的一行、一个头，变化量按这个头输出的欧氏距离计算。</p>
</section>
<script>
(()=>{
const data=PAYLOAD,root=document.getElementById('attention'),find=s=>root.querySelector(s)
const head=find('#head'),query=find('#query'),key=find('#key'),fields=['weight','effect']
for(let i=0;i<12;i++)head.add(new Option(i,i))
const cols=[[12,28,60],[22,86,134],[18,150,155],[143,203,136],[255,237,105]]
function tone(n){let i=Math.min(3,Math.floor(n*4));return 'rgb('+cols[i].map((x,j)=>Math.round(x+(cols[i+1][j]-x)*(4*n-i))).join(',')+')'}
const fmt=(f,x)=>f==='weight'?(x*100).toPrecision(5)+'%':x.toPrecision(5)
function row(){return data[query.value][head.value]}
function choose(f){let a=row()[f];key.value=a.indexOf(Math.max(...a));draw()}
const plots=fields.map((f,i)=>{
 const box=document.createElement('div');box.innerHTML='<b>'+(i?'屏蔽后的变化量':'注意力权重')+'</b><canvas width="640" height="640"></canvas><div class="legend">0<i></i><span></span></div><small class="rank"></small>';find('.plots').append(box)
 let c=box.querySelector('canvas');c.onclick=e=>{let b=c.getBoundingClientRect();key.value=Math.min(31,Math.floor(32*(e.clientY-b.top)/b.height))*32+Math.min(31,Math.floor(32*(e.clientX-b.left)/b.width));draw()};return box
})
function draw(){
 let j=key.valueAsNumber;if(!Number.isInteger(j)||j<0||j>=1024)return
 let r=row()
 plots.forEach((p,i)=>{
  let f=fields[i],a=r[f],m=Math.max(...a),c=p.querySelector('canvas').getContext('2d')
  a.forEach((x,n)=>{c.fillStyle=tone(x/m);c.fillRect(n%32*20,Math.floor(n/32)*20,20,20)})
  for(let [color,w] of [['#16232f',9],['white',4]]){c.strokeStyle=color;c.lineWidth=w;c.strokeRect(j%32*20+2,Math.floor(j/32)*20+2,16,16)}
  p.querySelector('span').textContent=fmt(f,m)
  p.querySelector('small').textContent='最大值在第 '+a.flatMap((v,k)=>v===m?[k]:[]).join('、')+' 块'
 })
 find('.readout').innerHTML=['第 '+j+' 块（行 '+Math.floor(j/32)+'，列 '+(j%32)+'）','匹配分数 '+fmt('score',r.score[j]),'权重 '+fmt('weight',r.weight[j]),'V 与原输出的距离 '+fmt('distance',r.distance[j]),'屏蔽后变化量 '+fmt('effect',r.effect[j])].map(v=>'<span>'+v+'</span>').join('')
}
query.onchange=head.onchange=key.oninput=draw;key.onchange=()=>{if(!key.validity.valid||!key.value)key.value=3;draw()};find('#topw').onclick=()=>choose('weight');find('#tope').onclick=()=>choose('effect');draw()
})()
</script>""".replace("PAYLOAD", json.dumps(rows, separators=(",", ":")))
Path("interactive.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>视觉注意力实验 · SmolVLM</title><body>'
    + s
    + "</body></html>",
    "utf8",
)
