"""Does refitting once a year (as in production) cost accuracy against refitting every 21 days?"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2])]
import numpy as np,pandas as pd
from contest import *; from score import table,PERIODS
f=load(); r,x=f.r.to_numpy(),f.vix2.to_numpy()
def y(start,name="gjr_vix"):
    lo=int(f.index.searchsorted(pd.Timestamp(start))); out=[]
    for yr in range(2014,2027):
        i0,i1=[int(f.index.searchsorted(pd.Timestamp(f"{q}-01-01"))) for q in (yr,yr+1)]
        if i0-lo<500: continue
        mu=r[lo:i0].mean(); e=r[lo:i1]-mu; k=i0-lo; h0=float(np.mean(e[:250]**2)); xx=x[lo:i1]
        th=fit(name,e[:k],xx[:k],None); s=SPEC[name][0](th[:-1],e,xx,h0); z=e[25:k]/np.sqrt(s[25:k]); q=tail(z); sg=np.sqrt(s[k:len(e)])
        out.append(pd.DataFrame({"sigma":sg*z.std(),**{n:mu+c*sg for c,n in zip(q,["v95","v99","v975","es975"])},"r":r[i0:i1]},index=f.index[i0:i1]))
    return pd.concat(out)
res=pd.read_pickle("/tmp/contest_all.pkl"); res["yearly2010"]=y("2010-01-04"); res["yearly2013"]=y("2013-01-03")
pd.set_option("display.width",200)
for p in ("selection","confirmation","reused_test"): print(p); print(table(res,*PERIODS[p],["gjr_vix","yearly2010","gru_hybrid"]+(["yearly2013"]))[0][["n","FZ0","pin1%","QLIKE","b99%","b97.5%","kup99","max99_250"]].round(3))
