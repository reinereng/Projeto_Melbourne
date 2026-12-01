import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd, warnings,time,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.metrics import r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm
P=Path(__file__).resolve().parent
def _base(nome):
    """Procura a base na pasta do script ou em disciplina/dados do repositório."""
    for p in (P / nome, P.parents[1] / 'disciplina' / 'dados' / nome):
        if p.exists():
            return p
    raise FileNotFoundError(nome)
D=pd.read_csv(_base('Data-Melbourne_F_fixed.csv'));D.index=pd.to_datetime(D[['Year','Month','Day']]);D=D.sort_index();dates=D.index;y=D['Energy Consumption'].to_numpy()/1000
F=pd.DataFrame(index=dates);F['gap']=dates.to_series().diff().dt.days
for k in [1,2]:
 a=2*np.pi*k*(dates.dayofyear-1)/365.25;F[f'sin{k}']=np.sin(a);F[f'cos{k}']=np.cos(a)
for k in range(1,7):F[f'dow{k}']=(dates.dayofweek==k).astype(float)
FOUR=['sin1','cos1','sin2','cos2'];CAL=FOUR+[f'dow{k}' for k in range(1,7)]
S=['Average Outflow','Average Inflow','Ammonia','Biological Oxygen Demand','Chemical Oxygen Demand','Total Nitrogen','Average Temperature','Maximum temperature','Minimum temperature','Average humidity','Average wind speed'];SENS=['prev_'+s for s in S]
for c in S:F['prev_'+c]=D[c].shift(1)
Y=pd.Series(y,index=dates);H=['gap']
for k in [1,2,3,7]:F[f'lag{k}']=Y.shift(k);H.append(f'lag{k}')
for k in [7,30]:F[f'avg{k}']=Y.shift(1).rolling(k,min_periods=1).mean();H.append(f'avg{k}')
F['ewm']=Y.shift(1).ewm(span=7,adjust=False).mean();H.append('ewm')
SPECS={'Media historica':('mean',None,[]),'Media exponencial':('ewm',None,[]),'Ridge historico':('ridge',None,H+CAL),'Ridge completo':('ridge',None,H+CAL+SENS),'Ensemble historico':('ensemble',None,H+CAL),'Ensemble completo':('ensemble',None,H+CAL+SENS),'ARMA(1,2)':('ar',(1,0,2),[]),'ARMAX(1,2) calendario':('ar',(1,0,2),CAL),'ARMAX(1,2) completo':('ar',(1,0,2),CAL+SENS),'SARIMAX(2,0,1) Fourier':('ar',(2,0,1),FOUR),'SARIMAX(2,0,1) Fourier+DOW':('ar',(2,0,1),CAL),'SARIMAX(2,0,1) completo':('ar',(2,0,1),CAL+SENS)}
# Validação: ETP_VALIDACAO=original (padrão: 4 blocos de 120 a partir de 487, como no artigo)
# ou ETP_VALIDACAO=1016 (4 blocos de 130 a partir de 496, fechando no registro 1.016).
import os
_VAL={'original':([487,607,727,847],120),'1016':([496,626,756,886],130)}[os.environ.get('ETP_VALIDACAO','original')]
SPLITS=[(f'val{i+1}',n,n+_VAL[1]) for i,n in enumerate(_VAL[0])]+[('test',1016,len(y))]
def models(kind):
 r=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10))
 h=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=10,random_state=42)
 rf=make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=40,max_depth=6,min_samples_leaf=10,random_state=42,n_jobs=1,max_features=.8))
 return [r] if kind=='ridge' else [r,h,rf]
def run(name):
 kind,order,cols=SPECS[name];X=F[cols].to_numpy() if cols else None;out=[];fits=[];total=time.perf_counter()
 for part,a,b in SPLITS:
  warm=None
  groups=[np.arange(a,b)] if part!='test' else [np.arange(a,b)[dates[a:b].to_period('M')==m] for m in dates[a:b].to_period('M').unique()]
  for ids in groups:
   n=ids[0];end=ids[-1]+1;t=time.perf_counter();conv=True
   if kind=='mean':pred=np.repeat(y[:n].mean(),len(ids))
   elif kind=='ewm':pred=F['ewm'].iloc[ids].to_numpy()
   elif kind=='ar':
    if X is not None:
     z=SimpleImputer(strategy='median').fit(X[:n]).transform(X[:end]);z=StandardScaler().fit(z[:n]).transform(z)
    else:z=None
    yy=y/100
    mod=SARIMAX(yy[:n],exog=None if z is None else z[:n],order=order,trend='c',enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=True)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');res=mod.fit(disp=False,maxiter=100,start_params=warm)
     if not res.mle_retvals['converged']:res=mod.fit(start_params=res.params,disp=False,maxiter=150)
    conv=bool(res.mle_retvals['converged']);warm=res.params if conv else None
    fil=SARIMAX(yy[:end],exog=z,order=order,trend='c',enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=True).filter(res.params)
    pred=np.asarray(fil.fittedvalues)[ids]*100
   else:
    pp=[]
    for model in models(kind):model.fit(X[1:n],y[1:n]);pp.append(model.predict(X[ids]))
    pred=np.mean(pp,axis=0)
   fits.append([name,part,str(dates[n].date()),n,len(ids),conv,time.perf_counter()-t]);out.extend([[name,part,str(dates[i].date()),y[i],float(p)] for i,p in zip(ids,pred)])
 print(name,round(time.perf_counter()-total,1),'seconds',sum(not x[5] for x in fits),'nonconverged',flush=True);return out,fits

def metrics(g):
 a=g.real.to_numpy();b=g.pred.to_numpy();e=a-b
 return {'RMSE':np.sqrt(np.mean(e**2)),'R2':r2_score(a,b),'MAE':np.mean(abs(e)),'MAPE':100*np.mean(abs(e/a)),'n':len(g)}
def dm(a,b,L=7):
 d=a*a-b*b;n=len(d);z=d-d.mean();v=z@z/n
 for k in range(1,L+1):v+=2*(1-k/(L+1))*(z[k:]@z[:-k])/n
 se=np.sqrt(max(v,0)/n);stat=d.mean()/se if se else np.nan
 return d.mean(),stat,2*norm.sf(abs(stat)),d.mean()-1.96*se,d.mean()+1.96*se

def save(out,fits):
 R=pd.DataFrame(out,columns=['model','part','date','real','pred']);T=pd.DataFrame(fits,columns=['model','part','start','n_train','n_pred','converged','seconds']);R.to_csv(P/'etp_previsoes_comparaveis.csv',index=False);T.to_csv(P/'etp_ajustes_comparaveis.csv',index=False);rows=[];fold=[]
 for name,g in R.groupby('model'):
  v=g[g.part!='test'];t=g[g.part=='test'];vv=pd.DataFrame([metrics(f) for _,f in v.groupby('part')]);
  for k,f in g.groupby('part'):fold.append({'model':name,'part':k,**metrics(f)})
  rows.append({'model':name,**{'val_'+k:vv[k].mean() for k in ['RMSE','R2','MAE','MAPE']},'val_R2_pooled':metrics(v)['R2'],**{'test_'+k:v for k,v in metrics(t).items()},'seconds_test':T[(T.model==name)&(T.part=='test')].seconds.sum(),'nonconverged':(~T[T.model==name].converged).sum()})
 summary=pd.DataFrame(rows).sort_values('val_RMSE');summary.to_csv(P/'etp_metricas_comparaveis.csv',index=False);pd.DataFrame(fold).to_csv(P/'etp_metricas_por_rodada.csv',index=False)
 p=R[R.part=='test'].pivot(index='date',columns='model',values='pred');real=R[R.part=='test'].groupby('date').real.first();e=p.rsub(real,axis=0);comp=[]
 for a,b in itertools.combinations(e.columns,2):
  diff,stat,pv,lo,hi=dm(e[a].to_numpy(),e[b].to_numpy());comp.append([a,b,diff,stat,pv,lo,hi,dm(e[a].to_numpy(),e[b].to_numpy(),0)[2],dm(e[a].to_numpy(),e[b].to_numpy(),14)[2]])
 C=pd.DataFrame(comp,columns=['A','B','mean_squared_loss_A_minus_B','DM_HAC7','p_HAC7','CI95_lo','CI95_hi','p_HAC0','p_HAC14']);C['p_Holm_all']=multipletests(C.p_HAC7,method='holm')[1] if len(C) else [];C.to_csv(P/'etp_diebold_mariano.csv',index=False)
if __name__=='__main__':
 out=[];fits=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  fut={pool.submit(run,k):k for k in SPECS}
  for f in as_completed(fut):
   a,b=f.result();out.extend(a);fits.extend(b);save(out,fits)
 print('DONE',flush=True)
