"""Does the field know something the board does not? (EXPERIMENTS.md 2026-12-21)

Projected roster % at lock (Footballguys, as /optimizer/pool serves it) against
the board's residual, and as a POSITIVE weight in the lineup build. Eight skill
slots under $56,000, no defense. Ownership is field behaviour that already
holds Sunday's news and, indirectly, the betting lines. Research only.
Add new weeks to WEEKS; the slate must have been uploaded that week.

    python experiments/ownership_signal.py
"""
import json,pathlib,subprocess,sys,warnings,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
warnings.filterwarnings("ignore")
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from nfl_projections import optimizer as opt
from nfl_projections.opportunity import load_weekly,_points
D=ROOT/'_cache'/'own_pools'
FIX={"JAC":"JAX","LAR":"LA","WSH":"WAS"}; WEEKS=[6,7,8,9,10,11,12,14,15]
SLOTS={k:v for k,v in opt.ROSTER_SLOTS.items() if k!="DEF"}
def frames():
    D.mkdir(parents=True,exist_ok=True)
    for w in WEEKS:                       # urllib gets a 403 here; curl does not
        if not (D/f'pool{w}.json').exists():
            subprocess.run(['curl','-sf','-o',str(D/f'pool{w}.json'),f'https://nfl-api.nickknows.net/optimizer/pool?season=2026&week={w}'],check=True)
    s=load_weekly([2026]).copy(); s['pts']=_points(s); s=s[s.player_display_name.notna()]
    act={(int(w),opt.normalize_name(n)+'|'+t):float(p) for w,n,t,p in zip(s.week,s.player_display_name,s.team,s.pts)}
    out={}
    for w in WEEKS:
        p=pd.DataFrame(json.load(open(f'{D}/pool{w}.json'))['data'])
        p=p[p.position.isin(['QB','RB','WR','TE'])&p.projected_points.notna()&~p.injury_flag.fillna('').isin(opt.EXCLUDED_INJURY_STATUSES)].copy()
        p['team']=p.team.replace(FIX); k=p.nickname.map(opt.normalize_name)+'|'+p.team
        p['actual']=[act.get((w,x)) for x in k]; p['played']=p.actual.notna(); p['actual']=p.actual.fillna(0.); p['week']=w
        p['listed']=p.ownership.notna(); p['own']=p.ownership.fillna(0.)
        out[w]=p.reset_index(drop=True)
    return out
def task(a):
    w,p,name,col,kw=a
    df=pd.DataFrame({"Nickname":p.nickname,"Position":p.position,"Roster Position":p.position,"Team":p.team,"Salary":p.salary,"FPPG":p.fppg.fillna(0),"fanduel_fantasy_points":col})
    lus=opt.optimize_lineups(df,num_lineups=5,salary_cap=56000,roster_slots=SLOTS,rb_vs_opposing_def=False,**kw)
    A=dict(zip(p.nickname,p.actual)); 
    v=[sum(A[n] for n in l["Nickname"]) for l in lus]
    return w,name,v,list(lus[0]["Nickname"]) if lus else []
if __name__=='__main__':
    t=time.time(); F=frames(); jobs=[]
    allp=pd.concat(F.values()); allp.to_parquet(f'{D}/allpool.parquet')
    for w,p in F.items():
        p=p[p.listed].reset_index(drop=True)   # same main-slate population for every arm
        for lam in(0,.05,.1,.2,.4): jobs.append((w,p,f'board+{lam}own',p.projected_points+lam*p.own,{}))
        jobs.append((w,p,'ownership only',p.own+.001*p.projected_points,{}))
        jobs.append((w,p,'FPPG',p.fppg.fillna(0),{}))
        jobs.append((w,p,'board, 1/team',p.projected_points,{'max_per_team':1}))
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(task,jobs))
    T1=pd.DataFrame([(w,n,v[0] if v else np.nan) for w,n,v,_ in R],columns=['week','arm','s']).pivot(index='arm',columns='week',values='s')
    T5=pd.DataFrame([(w,n,np.mean(v)) for w,n,v,_ in R],columns=['week','arm','s']).pivot(index='arm',columns='week',values='s')
    for lab,T in(('TOP 1 (8 skill slots, no DEF)',T1),('TOP 5 mean',T5)):
        T['mean']=T.mean(axis=1); d=T[WEEKS]-T.loc['board+0own',WEEKS]; T['vs board']=d.mean(axis=1); T['se']=d.std(axis=1,ddof=1)/3; T['wks ahead']=(d>0).sum(axis=1)
        print(lab); print(T.round(1).to_string())
    # residual
    r=allp[allp.listed&allp.played&(allp.projected_points>=4)].copy(); r['y']=r.actual-r.projected_points
    def slope(r,ctrl):
        X=np.column_stack([np.ones(len(r)),r.own]+([r.projected_points] if ctrl else [])+([r.salary/1000] if ctrl=='sal' else [])); y=r.y.values
        b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; B=np.linalg.inv(X.T@X); M=sum(np.outer(X[r.week==w].T@e[r.week==w],X[r.week==w].T@e[r.week==w]) for w in WEEKS); se=np.sqrt((B@M@B*9/8)[1,1]); return b[1],se
    for c in(False,True,'sal'):
        b,se=slope(r,c); print('residual on ownership, controls',c,'n',len(r),f'slope {b:+.3f} CI [{b-2.31*se:+.3f},{b+2.31*se:+.3f}]')
    for pos in('QB','RB','WR','TE'):
        q=r[r.position==pos]; b,se=slope(q,True); print(pos,len(q),f'{b:+.3f} ±{2.31*se:.3f}')
    dm=[]
    for w in WEEKS:
        tr,te=r[r.week!=w],r[r.week==w]; x=np.column_stack([np.ones(len(tr)),tr.own]); a,b=np.linalg.lstsq(x,tr.y,rcond=None)[0]
        for thr in (4,8):
            z=te[te.projected_points>=thr]; dm.append((thr,w,(abs(z.y-b*(z.own-tr.own.mean())).mean()-abs(z.y).mean())))
    dm=pd.DataFrame(dm,columns=['thr','w','d']); print('LOWO centered, MAE change (- better)'); print(dm.pivot(index='thr',columns='w',values='d').assign(mean=lambda x:x.mean(axis=1)).round(3).to_string())
    r['b']=pd.cut(r.own,[-1,2,5,10,20,100]); print(r.groupby('b').agg(n=('y','size'),board=('projected_points','mean'),actual=('actual','mean'),resid=('y','mean')).round(2).to_string())
    g=r[r.projected_points>=8]; print('bias proj>=8 by pos'); print(g.groupby('position').y.agg(['size','mean','sem']).round(2).to_string())
    print('played rate when listed',allp[allp.listed].groupby('week').played.mean().round(2).to_dict()); print('sec',round(time.time()-t))
