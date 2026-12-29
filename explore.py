"""Embed the saved observations. No remote scripts or live inference."""
import json
from pathlib import Path

data = json.loads(Path("evidence/results.json").read_text())
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>从同一句开头到不同的回答</title><body><section id="reader">
<style>
#reader{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#1a3041;max-width:760px;margin:18px auto;padding:15px;border:1px solid #b7c5d1;background:white;box-sizing:border-box}
#reader h3{font-size:20px;margin:6px 0 11px;border:0;padding:0;color:#172d3e}
#reader .hint{font-size:14px;line-height:1.6;color:#455a6d}
#reader select,#reader button{font:inherit;line-height:1.45;max-width:100%;background:white;border:1px solid #7e95a8;border-radius:4px;color:#193e57;margin:3px 4px 4px 0;padding:4px 9px;cursor:pointer}
#reader button[aria-pressed=true]{background:#185779;color:white;border-color:#185779}
#reader .dot{display:inline-block;width:18px;height:18px;border-radius:50%;margin-right:9px;vertical-align:middle}
#reader .row{display:grid;grid-template-columns:82px 1fr 73px;align-items:center;gap:5px;margin:8px 0;font-variant-numeric:tabular-nums}
#reader .row b{display:block;height:15px;background:#21638a}
#reader .row span:last-child{text-align:right}
#reader #answer{font-size:20px;margin:9px 0;min-height:36px}#reader #answer strong{background:#fbe5cf;color:#813903;padding:2px}
#reader output{display:block;margin:9px 0;line-height:1.65}
#reader hr{margin:22px 0 18px;border:none;border-top:1px solid #bfced9}
#reader .step{padding:5px 11px;margin:3px 4px 2px 0}
#reader .scores{font-size:16px;margin:8px 0;font-variant-numeric:tabular-nums}
</style>
<h3>逐步看下一词的选择</h3>
<div class="hint">SmolVLM 实测记录。切换图片与问题，比较同一步的预测。</div>
<span id="ball" class="dot"></span><select id="which" aria-label="选择图片和问题"><option value="A">红圆 · 问颜色</option><option value="B">蓝圆 · 问颜色</option><option value="C">红圆 · 问形状</option><option value="D">蓝圆 · 问形状</option></select>
<div id="steps"></div>
<div id="answer" aria-live="polite"></div>
<div class="hint" id="detail"></div>
<div id="rank"></div>
<div class="hint">上面列出概率最高的四项，概率按完整词表计算。橙色标出这一步选中的词元。</div>
<hr>
<h3>只改第四步能读到的内容</h3>
<div class="hint">固定问题为问颜色，固定已生成的开头为 The object is。以下控制独立于上面的问答。</div>
<div><label>以哪次为准　<select id="base"><option value="AB">红圆</option><option value="BA">蓝圆</option></select></label></div>
<select id="mode" aria-label="选择缓存或读图条件">
<option value="base">保持原样</option><option value="image">只换图像位置的缓存</option>
<option value="rest">只换其余位置的缓存</option><option value="all">换掉全部历史缓存</option>
<option value="direct_off">只禁止 is 读图</option><option value="blocked">图后全部位置都禁止读图</option></select>
<output id="setup"></output><div class="scores" id="difference"></div>
<div id="winner" aria-live="polite"></div>
<div class="hint">后两项改了注意力可见范围。最后一项从图像结束处开始重算后面的文字，强制保留相同的三个词元。</div>
</section><script>
(()=>{
const data=DATA, $=id=>document.getElementById(id)
let step=3
const token=x=>x.text==='<end_of_utterance>'?'结束':x.text.trim()
function render(){
 const t=data.traces[$('which').value]
 $('ball').style.background=t.color
 step=Math.min(step,t.steps.length-1)
 $('steps').replaceChildren()
 t.steps.forEach((s,i)=>{
 let btn=document.createElement('button')
 btn.className='step';btn.textContent=i+1;btn.setAttribute('aria-label','第 '+(i+1)+' 步')
 btn.setAttribute('aria-pressed',i===step);btn.onclick=()=>{step=i;render()};$('steps').append(btn)
 })
 let item=t.steps[step]
 const done=t.steps.slice(0,step).map(s=>s.top[0].text).join('')
 $('answer').textContent=done+' '
 const word=document.createElement('strong');word.textContent=token(item.top[0]);$('answer').append(word)
 $('detail').textContent=(step?'本轮新输入为 '+token(t.steps[step-1].top[0])+'，没有重跑视觉编码器。':'本轮读入图片、问题与模板。')+'计算后缓存长度为 '+item.length+'。'
 $('rank').replaceChildren()
 item.top.forEach(v=>{
 const d=document.createElement('div');d.className='row'
 const a=document.createElement('span'), b=document.createElement('div'), bar=document.createElement('b'), c=document.createElement('span')
 a.textContent=token(v);bar.style.width=(100*v.p)+'%';b.append(bar);c.textContent=(v.p*100).toFixed(2)+'%';d.append(a,b,c);$('rank').append(d)
 })
}
function swap(){
 let pair=$('base').value, k=$('mode').value
 const z=data.comparisons[pair].trials[k] || data.traces[pair[0]][k]
 let [a,b]=z.candidates.map(v=>v.logit),[x,y]=pair==='AB'?['红圆','蓝圆']:['蓝圆','红圆']
 $('setup').textContent=({base:'全部缓存来自'+x+'。',image:'图像位置来自'+y+'，其余位置来自'+x+'。',rest:'图像位置来自'+x+'，其余位置来自'+y+'。',all:'全部缓存来自'+y+'。',direct_off:'先前各位置仍可读图，只有最后的 is 不能直接读图。',blocked:'所有图后文字都不能读图。红圆和蓝圆的整张分数表相同。'})[k]
 $('difference').textContent='red 得分 '+a.toFixed(3)+'，blue 得分 '+b.toFixed(3)+'。差值 '+(a-b).toFixed(3)+'。'
 $('winner').textContent='下一词为 '+token(z.top[0])+'，在完整词表中的概率为 '+(100*z.top[0].p).toFixed(2)+'%。'
}
$('which').onchange=render;$('base').onchange=$('mode').onchange=swap;render();swap()
})()</script></body></html>"""
Path("interactive.html").write_text(page.replace("DATA",json.dumps(data,separators=(",",":"))),"utf8")
