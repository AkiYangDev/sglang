from pathlib import Path
import json

cases = json.loads(Path('results.json').read_text())['cases'][:5]
data = json.loads(Path('vision.json').read_text())['records']
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepSeek V4.1 Flash 1214 图像实验</title><body><section id="reader">
<style>
#reader{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#192c3e;max-width:790px;margin:18px auto;padding:14px;border:1px solid #cbd6df;background:white;text-align:left;box-sizing:border-box}
#reader h3{margin:10px 0;font-size:19px;border:0;padding:0}
#reader select,#reader button{font:inherit;line-height:1.5;max-width:100%;color:#154668;background:white;border:1px solid #7192a5;padding:4px 8px;margin:4px 4px 4px 0;border-radius:4px}
#reader canvas{max-width:100%;display:block;margin:16px auto;cursor:crosshair;touch-action:manipulation}
#reader output{display:block;margin:8px auto;min-height:3.2em;line-height:1.7;overflow-wrap:anywhere}
#reader .explain{font-size:14px;line-height:1.7;color:#42596e}
#reader hr{border:none;border-top:1px solid #cbd6df;margin:21px 0}
</style>
<h3>左上角改了 36 个像素</h3>
<div class="explain">DeepSeek-V4.1-Flash-1214 实际视觉权重 · CPU FP32</div>
<label>观察位置　<select id="stage"></select></label>
<output id="howmany"></output>
<canvas id="heat" aria-label="各位置的向量差值" role="img"></canvas>
<div class="explain">灰格表示差值为零，蓝色越深，向量差值的均方根越大。各层独立使用对数色阶，跨层请比较数值。点格子查看。</div>
<button id="goFirst">左上角</button><button id="goLast">右下角</button>
<output id="value" aria-live="polite"></output>
<hr>
<h3>图像段中每一行的排法</h3>
<label>原图尺寸　<select id="size"></select></label>
<output id="formula"></output>
<canvas id="layout" role="img" aria-label="蓝色为内容，棕色为换行"></canvas>
<div class="explain">蓝色为内容，橙色为换行。图像段首尾两个位置未画出。点击格子，或用下面的按钮选取。</div>
<button id="firstCell">第一组</button><button id="lastCell">最后一组</button><button id="newline">末尾换行</button>
<output id="position" aria-live="polite"></output>
</section><script>
(()=>{
const cases=CASES, data=DATA, $=id=>document.getElementById(id)
const stage=$('stage'), size=$('size')
for(const k of Object.keys(data)){
 if(k==='span')continue
 const title={patches:'预处理后',embed:'图块线性投影后',attention_1:'第一层注意力残差相加后',norm:'ViT 最终归一化后',aligner:'Aligner 输出'}[k]||('第 '+k.slice(6)+' 层结束')
 stage.add(new Option(title,k))
}
stage.value='attention_1'
for(const row of cases)size.add(new Option(row.width+' × '+row.height))
function plot(id,h,w,fill,pos,click){
 const c=$(id),s=Math.floor(Math.min(1220/w,736/h)),ctx=c.getContext('2d')
 c.width=w*s;c.height=h*s;c.style.width=(w*s/2)+'px'
 for(let i=0;i<w*h;i++){
 let x=i%w*s,y=Math.floor(i/w)*s
 ctx.fillStyle=fill(i);ctx.fillRect(x,y,s-2,s-2)
 if(i===pos){ctx.lineWidth=4;ctx.strokeStyle='#b7270d';ctx.strokeRect(x+2,y+2,s-6,s-6)}
 }
 c.onclick=e=>{let r=c.getBoundingClientRect();click(Math.floor((e.clientY-r.top)/r.height*h)*w+Math.floor((e.clientX-r.left)/r.width*w))}
}
function heat(pos){
 let d=data[stage.value],z=d.rms,w=z.length===190?19:55
 if(pos===undefined)pos=z.length-1
 const vals=z.filter(x=>x>0).map(x=>Math.log(x)),lo=Math.min(...vals),hi=Math.max(...vals)
 plot('heat',z.length/w,w,i=>z[i]?'hsl(201,59%,'+(hi===lo?35:84-57*(Math.log(z[i])-lo)/(hi-lo))+'%)':'#dfe6eb',pos,heat)
 $('howmany').textContent='共 '+z.length+' 个位置，每个向量有 '+d.shape.slice(1).reduce((a,b)=>a*b)+' 个数。差值均方根大于 0.000001 的位置有 '+d.over_1e_6+' 个。'
 $('value').textContent='第 '+(1+Math.floor(pos/w))+' 行，第 '+(pos%w+1)+' 列。这个位置的差值均方根为 '+Number(z[pos].toPrecision(5))+'。'
}
function layout(pos){
 const d=cases[size.selectedIndex],[a,b]=d.grid,[h,w]=d.cells
 if(pos===undefined)pos=h*(w+1)-2
 const i=Math.floor(pos/(w+1)),j=pos%(w+1)
 plot('layout',h,w+1,k=>k%(w+1)===w?'#c26129':'#5189a7',pos,layout)
 $('formula').textContent='ViT 网格为 '+a+' 行 × '+b+' 列。'+h+' × '+w+' 个内容位置，加 '+h+' 个换行和首尾两个位置，共 '+d.length+' 个位置。'
 const ids=[]
 for(let r=i*3;r<Math.min(a,i*3+3);r++)for(let c=j*3;c<Math.min(b,j*3+3);c++)ids.push(r*b+c+1)
 $('position').textContent='图像段第 '+(pos+2)+' 个位置。'+(j===w?'第 '+(i+1)+' 行的换行向量。':'第 '+d.layout[pos+1]+' 个内容向量，取图块 '+ids.join('、')+'。'+(ids.length<9?'另外 '+(9-ids.length)+' 格补零。':''))
}
stage.onchange=()=>heat();size.onchange=()=>layout()
$('goFirst').onclick=()=>heat(0);$('goLast').onclick=()=>heat()
$('firstCell').onclick=()=>layout(0);$('lastCell').onclick=()=>layout();$('newline').onclick=()=>layout(cases[size.selectedIndex].length-3)
heat();layout()
})()</script></body></html>"""
Path('interactive.html').write_text(page.replace("CASES",json.dumps(cases)).replace("DATA",json.dumps(data)),'utf8')
