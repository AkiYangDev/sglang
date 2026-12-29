"""Self-contained explorer for the measured red-circle projection."""

import base64
import json
from pathlib import Path

r = json.loads(Path("evidence/connector.json").read_text())["trace"]
payload = {
    k: r[k]
    for k in [
        "order",
        "parts",
        "positions",
        "first_output",
        "first_input",
        "coefficients",
    ]
}
s = """<section id="inspect">
<style>
#inspect{max-width:820px;margin:1.4em auto;border:1px solid #a9b9c7;color:#172f45;background:white;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;padding:16px}
#inspect *{box-sizing:border-box}
#inspect h2{font-size:1.2em;padding:0;margin:.1em 0}
#inspect p{margin:.55em 0}
#inspect .ctrl{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:.7em 0}
#inspect :is(button,input){font:inherit;font-size:.97em;padding:3px 9px;border-radius:4px;color:#1d4b69;border:1px solid #b4c5ce;background:#fafcfe}
#inspect button{cursor:pointer}
#inspect input{width:5.8em}
#inspect .grids{display:grid;grid-template-columns:1fr 1.12fr;gap:14px}
#inspect canvas{width:100%;height:auto;display:block;cursor:crosshair;touch-action:manipulation}
#inspect .tiles{display:grid;grid-template-columns:repeat(4,1fr);grid-template-rows:repeat(4,1fr);gap:3px;flex:1}
#inspect .tiles button{font-size:1em;border-radius:0;line-height:1.55;border:0;color:#143e5b;background:#e4f1f7;padding:0;font-variant-numeric:tabular-nums}
#inspect .tiles button.negative{background:#fceade;color:#8b3214}
#inspect .tiles button.marked{outline:3px solid #16324a;outline-offset:-3px}
#inspect .tiles small{display:block;font-size:.84em}
#inspect .tbox{display:flex;flex-direction:column}
#inspect .output{padding:.35em 0;border-bottom:1px solid #c7d3dd;font-weight:600}
#inspect .tip{font-size:.92em;color:#41586b}
#inspect .field{font-variant-numeric:tabular-nums}
@media(max-width:610px){#inspect{padding:10px;font-size:14px}#inspect .grids{grid-template-columns:100%}#inspect .tiles button{min-height:49px}#inspect canvas{max-width:350px;margin:auto}#inspect .ctrl{gap:5px}}
</style>
<h2>沿着一个图块查看投影结果</h2>
<p>点选图块，黑框圈出同一组的 16 块。右侧或下方的数字是各块对本组第一个输出数的小计，按原图位置排列。也可以直接点小计。</p>
<div class="ctrl"><label>图块编号 <input id="patch" type="number" value="528" min="0" max="1023" step="1"></label>
<button data-id="528">528</button><button data-id="529">529</button><button data-id="532">532</button></div>
<div class="grids">
<div><b>编码器输出 · 32 × 32</b><canvas width="640" height="640" aria-label="可点选的红圆图块"></canvas></div>
<div class="tbox"><b class="group"></b><div class="tiles"></div></div>
</div>
<div aria-live="polite" class="field"><p class="output"></p><p class="explain"></p></div>
<p class="tip">试着依次选 528、529、532。观察组号、组内位置和系数。这里显示的是红圆图的实测特征，模拟加 1 时只改选中行的第一个数。编号均从 0 开始。</p>
</section>
<script>
(()=>{
const t=PAYLOAD,root=document.querySelector('#inspect'),f=s=>root.querySelector(s),key=f('#patch'),canvas=f('canvas'),ctx=canvas.getContext('2d'),im=new Image()
const fmt=x=>x.toFixed(6),pick=id=>{key.value=id;draw()}
root.querySelectorAll('[data-id]').forEach(b=>b.onclick=()=>pick(b.dataset.id))
canvas.onclick=e=>{let r=canvas.getBoundingClientRect(),axis=z=>Math.min(31,Math.max(0,Math.floor(z*32)));pick(32*axis((e.clientY-r.top)/r.height)+axis((e.clientX-r.left)/r.width))}
function draw(){
let n=key.valueAsNumber
if(!Number.isInteger(n)||n<0||n>1023||!im.naturalWidth)return
let g=t.order.findIndex(a=>a.includes(n)),j=t.order[g].indexOf(n),x=n%32,y=Math.floor(n/32),xx=Math.floor(x/4)*80,yy=Math.floor(y/4)*80
ctx.drawImage(im,0,0,640,640)
for(let i=0;i<=32;i++){ctx.lineWidth=i%4?1:2;ctx.strokeStyle=i%4?'#98a9b9':'#5e7382';ctx.beginPath();ctx.moveTo(i*20,0);ctx.lineTo(i*20,640);ctx.moveTo(0,i*20);ctx.lineTo(640,i*20);ctx.stroke()}
ctx.fillStyle='#ffdf25';ctx.fillRect(x*20,y*20,20,20)
for(let [color,b] of [['white',8],['#122d42',4]]){ctx.strokeStyle=color;ctx.lineWidth=b;ctx.strokeRect(xx+2,yy+2,76,76)}
f('.group').textContent='第 '+g+' 组 · 16 项小计'
f('.tiles').replaceChildren(...t.order[g].map((k,i)=>{let b=document.createElement('button'),a=t.parts[g][i];b.className=(a<0?'negative ':'')+(n===k?'marked':'');b.innerHTML='<b>'+k+'</b><small>'+(a>=0?'+':'')+a.toFixed(4)+'</small>';b.onclick=()=>pick(k);return b}))
const coef=t.coefficients[j],sum=t.parts[g].reduce((a,b)=>a+b,0)
f('.output').textContent='第 '+n+' 块 → 第 '+g+' 组的第 '+j+' 号位置 → 语言模型输入第 '+t.positions[g]+' 行'
f('.explain').textContent='这块占组内第 '+j*768+' 到 '+(j*768+767)+' 列。16 项相加得 '+fmt(sum)+'，模型实际输出为 '+fmt(t.first_output[g])+'。把该块第一个数从 '+fmt(t.first_input[n])+' 加到 '+fmt(t.first_input[n]+1)+'，按投影系数计算，本组的第一个输出数将增加 '+fmt(coef)+'，变为 '+fmt(sum+coef)+'。'
}
key.oninput=draw;key.onchange=()=>{if(!key.value||!key.validity.valid)pick(528)};im.onload=draw;im.src='data:image/png;base64,INPUTPNG'
})()
</script>"""
s = s.replace("PAYLOAD", json.dumps(payload, separators=(",", ":"))).replace(
    "INPUTPNG", base64.b64encode(Path("evidence/red.png").read_bytes()).decode()
)
Path("interactive.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>从图块到投影结果</title><body>'
    + s
    + "</body></html>",
    "utf8",
)
