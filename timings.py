from pathlib import Path
import sqlite3,re,sys,statistics as st,json,csv,collections
def rows(root):
    files=sorted(Path(root).glob('*_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler*.db'))
    assert len(files)==8
    for path in files:
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        db.execute('pragma query_only=on')
        rank,dev=db.execute('select * from RANK_DEVICE_MAP').fetchone()
        tables=[t[0] for t in db.execute("select name from sqlite_schema where type='table'")]
        assert 'TASK' not in tables
        counts={}
        def events(t,where):
            n=db.execute('select count(*) from '+t).fetchone()[0]
            m,h=db.execute('select count(*),count(s.id) from '+t+' a left join STRING_IDS s on a.name=s.id').fetchone()
            assert n==m==h
            counts[t]=n
            return list(db.execute(f'select cast(a.startNs as int),cast(a.endNs as int),a.globalTid,s.value from {t} a join STRING_IDS s on a.name=s.id where {where} order by 1'))
        py=events('PYTORCH_API',"s.value glob 'step*' or s.value glob 'scheduler.*' or s.value in ('aten::copy_','aten::_to_copy','aten::to','gloo:gather','gloo:broadcast')")
        cn=events('CANN_API',"s.value in ('aclmdlRIExecuteAsync','aclrtSynchronizeStream','aclrtMemcpy','aclrtSynchronizeDeviceWithTimeout')")
        db.close()
        runs=[r for r in py if r[3]=='scheduler.run_batch']
        allsteps=[]
        for i,(a,b,t,_) in enumerate(runs):
            f=[x for x in py if x[2]==t and x[3].startswith('step[') and a<=x[0]<b]
            end=runs[i+1][0] if i<len(runs)-1 else None
            row=dict(rank=rank,device=dev,step=i+1,host_start_ns=a,mode='EXTEND' if any('EXTEND' in x[3] for x in f) else 'decode',batch=b-a,cycle=end-a if end else None)
            for name in ['get_next_batch_to_run','recv_requests','process_batch_result','process_input_requests']:
                row[name]=sum(y-x for x,y,k,n in py if k==t and n=='scheduler.'+name and end and b<=x<end)
            for x,y,k,n in f:
                p=n.split('[')[1].split()[0]
                if p=='DRAFT':
                    sync0=[h-l for l,h,u,k0 in cn if u==t and k0=='aclrtSynchronizeStream' and a<=l<h<=x]
                    row['before_draft_sync']=sum(sync0)
                    row['before_draft_count']=len(sync0)
                    row['before_draft_elapsed']=x-a
                row[p]=y-x
                row[p+'_bs']=int(re.search('bs=(\d+)',n)[1])
                inside=[w for w in cn if w[2]==t and x<=w[0]<y]
                graph=[q for q in inside if q[3]=='aclmdlRIExecuteAsync']
                if p=='EXTEND':continue
                if len(graph)!=1: print('graphs!',rank,i,n,len(graph));continue
                g=graph[0][0]
                row[p+'_graph_ns']=g
                copies=[w for w in py if w[2]==t and x<=w[0]<y and w[3]=='aten::copy_']
                sync=[w for w in inside if w[3]=='aclrtSynchronizeStream' and w[1]<=g and any(c[0]<=w[0] and w[1]<=c[1] for c in copies)]
                row[p+'_pre_sync']=sum(h-l for l,h,_,_ in sync)
                row[p+'_sync_count']=len(sync)
                if sync:
                    z=max(sync,key=lambda w:w[1]-w[0])
                    row[p+'_sync_to_graph']=g-z[1]
                    row[p+'_sync_rel_ns']=z[0]-a
                    row[p+'_sync_end_rel_ns']=z[1]-a
                    cp=[h-l for l,h,_,n in inside if n=='aclrtMemcpy' and 0<=l-z[1]<100000]
                    if cp:row[p+'_memcpy']=cp[0]
            if 'DRAFT' in row:
                row['to_draft_graph_sync']=row['before_draft_sync']+row['DRAFT_pre_sync']
                row['submit_delay']=row['DRAFT_graph_ns']-a
            allsteps.append(row)
        yield rank,counts,allsteps
if __name__=='__main__':
    root=sys.argv[1]; data=list(rows(root));out=[r for i,c,rr in data for r in rr]
    for i,c,rr in data:print(i,c,len(rr),[r['step'] for r in rr if r['mode']=='EXTEND'])
    with open(root+'/steps.csv','w') as fd:
        w=csv.DictWriter(fd,fieldnames=list(dict.fromkeys(k for row in out for k in row)));w.writeheader();w.writerows(out)
    for r in out:
        if r['rank']==0:print(r['step'],r['mode'],*[round((r.get(k) or 0)/1e6,2) for k in ('cycle','batch','DRAFT_pre_sync','VERIFY_pre_sync','process_batch_result','get_next_batch_to_run')])
