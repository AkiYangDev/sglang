"""Plot the measured intervals with the same x scale, excluding the collective."""
import csv, json, zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
x=Path("rank5_gaps.csv")
rows=list(csv.DictReader(x.open()))
fig,(a,b)=plt.subplots(2,1,figsize=(11,6.0),height_ratios=[1,1.2])
ink='#162c42'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'font.size':10})
labels=['1202 port','PR stack']
colors=['#215aaa','#008276','#7839a7','#ffdfb2']
tags=['ref54','combo55']
for i,(tag,label,color) in enumerate(zip(tags,labels,colors)):
    r=next(z for z in rows if z['tag']==tag and z['step']=='3' and z['layer']=='20')
    ops=next(v for v in json.loads(zipfile.ZipFile(Path(tag)/'ranks.zip').read('ranks.json')) if v['stage']=='prefill' and v['rank']==5)['calls'][99]
    offset=0
    for j,name in enumerate(['gate','quant','copy','moe']):
        wait=float(r['gap_'+name])
        a.barh(1-i,wait,left=offset,height=.46,color=colors[-1])
        offset+=wait
        if j==3:break
        d=ops['durations_us'][j]
        a.barh(1-i,d,left=offset,height=.46,color=colors[j])
        offset+=d
    assert abs(offset-(int(ops['timestamp_ns'])-int(ops['left_ns']))/1000)<.01
    a.text(offset+6,1-i,f'{offset:.1f} µs',va='center',weight='bold')
    pts=[z for z in rows if z['tag']==tag]
    b.plot(range(1,len(pts)+1),[float(z['total_gap']) for z in pts],lw=1.45,color=['#215aaa','#b44f13'][i],label=label,zorder=3-i)
a.set_title('Rank 5   /   Prefill step 3, layer 20   /   End of RMSNorm to start of MegaMoE',loc='left',weight='bold',pad=14)
a.set_yticks([1,0],labels)
a.set_xlim(0,550)
a.set_ylim(-.55,1.55)
a.set_xlabel('Time from RMSNorm completion (µs)')
a.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['MegaGate','DynamicMxQuant','TensorMove','Stream gaps'])],loc='upper right',ncol=4,frameon=False,fontsize=9)
b.set_title('Same-stream gaps across all 5 profiled steps   /   Layers 2–40 per step',loc='left',weight='bold',pad=12)
b.set_ylabel('Gap per layer (µs)')
b.set_xlim(.5,195.5)
b.set_ylim(-50,1520)
b.set_xticks([20+39*i for i in range(5)],['Step '+str(i+1) for i in range(5)])
for i in range(1,5):b.axvline(i*39+.5,color='#94a6b7',lw=.8)
b.legend(frameon=False,loc='upper right')
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if ax is a else 'y',color='#e1e9ef')
fig.subplots_adjust(hspace=.8,top=.91,left=.12,right=.965,bottom=.14)
fig.text(.12,.028,'16 concurrent requests, 16K/128. Separate profiling run. Gaps on one stream can overlap work on other streams or ranks.',fontsize=9,color='#4c657b')
fig.savefig('rank5.png',dpi=152)
