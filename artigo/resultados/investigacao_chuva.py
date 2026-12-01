import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np,zipfile
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
from scipy.stats import norm
P=Path(__file__).resolve().parent
def _base(nome):
    """Procura a base na pasta do script ou em disciplina/dados do repositório."""
    for p in (P / nome, P.parents[1] / 'disciplina' / 'dados' / nome):
        if p.exists():
            return p
    raise FileNotFoundError(nome)
D=pd.read_csv(_base('Data-Melbourne_F_fixed.csv'));D.index=pd.to_datetime(D[['Year','Month','Day']]);D=D.sort_index();D['energy']=D['Energy Consumption']/1000;D['flow']=D['Average Inflow']
start,end=D.index.min(),D.index.max();W=pd.DataFrame(index=pd.date_range(start-pd.Timedelta(days=30),end))
for st,s in [('086077','M'),('086210','B')]:
 with zipfile.ZipFile(P/f'IDCJAC0009_{st}_1800.zip') as z:a=pd.read_csv(z.open(z.namelist()[0]))
 a.index=pd.to_datetime(a[['Year','Month','Day']]);W[s+'_raw']=a.iloc[:,5];W[s+'_period']=a.iloc[:,6];W[s+'_quality']=a.iloc[:,7]
W['M']=W.M_raw.where(W.M_period.eq(1));W['B']=W.B_raw.where(W.B_period.eq(1)|W.B_raw.eq(0));W['original']=D['Total rainfall'];W['hybrid']=W.B.combine_first(W.M)
for s in ['M','B','hybrid','original']:
 for l in range(8):W[f'{s}_lag{l}']=W[s].shift(l)
 for k in [3,7,15]:W[f'{s}_sum{k}']=W[s].shift(1).rolling(k,min_periods=k).sum()
J=D.join(W);J['gap']=J.index.to_series().diff().dt.days
for a,b in [('sin',np.sin),('cos',np.cos)]:J[a]=b(2*np.pi*J.index.dayofyear/365.25);J['dow_'+a]=b(2*np.pi*J.index.dayofweek/7)
print('PERIOD',start,end,len(W.loc[start:end]),len(D));print('coverage')
for s in ['M','B']:
 a=W.loc[start:end];print(s,a[s+'_raw'].count(),a[s].count(),a[s+'_period'].gt(1).sum(),a[s+'_quality'].value_counts().to_dict())
ann=[]
for yr,g in J.groupby(J.index.year):
 a=W.loc[max(start,pd.Timestamp(yr,1,1)):min(end,pd.Timestamp(yr,12,31))];row={'year':yr,'n':len(g),'original_pos':g.original.gt(0).sum(),'original_sum':g.original.sum()}
 for s in ['M','B']:
  row.update({s+'_calendar_sum':a[s+'_raw'].sum(),s+'_paired_n':g[s].count(),s+'_paired_pos':g[s].gt(0).sum(),s+'_paired_sum':g[s].sum(),s+'_orig_paired_sum':g.loc[g[s].notna(),'original'].sum(),s+'_zero_wet':((g.original==0)&(g[s]>0)).sum(),s+'_zero_wet_ge1':((g.original==0)&(g[s]>=1)).sum()})
 ann.append(row)
ann=pd.DataFrame(ann);ann.to_csv(P/'chuva_comparacao_anual.csv',index=False);print(ann.to_string(index=False));print(J[['M','B','original']].corr())
corr=[]
for target in ['flow','energy']:
 for part,g in [('train',J.iloc[:1016]),('test',J.iloc[1016:]),('all',J)]:
  for s in ['original','M','B','hybrid']:
   for l in range(8):
    a=g[[target,f'{s}_lag{l}']].dropna();corr.append([target,part,s,l,len(a),a.iloc[:,0].corr(a.iloc[:,1])])
corr=pd.DataFrame(corr,columns=['target','part','station','lag','n','r']);corr.to_csv(P/'chuva_correlacao_lags.csv',index=False);print(corr.query("part=='train'").pivot(index='lag',columns=['target','station'],values='r').round(3))
S=['Average Outflow','Average Inflow','Ammonia','Biological Oxygen Demand','Chemical Oxygen Demand','Total Nitrogen','Average Temperature','Maximum temperature','Minimum temperature','Average humidity','Average visibility','Average wind speed','Maximum wind speed']
for c in S:J['prev_'+c]=J[c].shift(1)
for target in ['flow','energy']:
 for l in [1,2,3,7]:J[f'{target}_prev{l}']=J[target].shift(l)
 for k in [7,30]:J[f'{target}_avg{k}']=J[target].shift(1).rolling(k,min_periods=1).mean()
 J[f'{target}_ewm']=J[target].shift(1).ewm(span=7,adjust=False).mean()
scenarios={'A sem chuva':[], 'B original anterior':['original_lag1'], 'C Bonbeach anterior':['B_lag1'], 'D Moorabbin anterior':['M_lag1'], 'E Moorabbin lags 1–3':['M_lag1','M_lag2','M_lag3'], 'F Moorabbin acumulados':['M_lag1','M_sum3','M_sum7','M_sum15'], 'G hibrida acumulados':['hybrid_lag1','hybrid_sum3','hybrid_sum7','hybrid_sum15'], 'H Bonbeach acumulados':['B_lag1','B_sum3','B_sum7','B_sum15']}
def models(kind):
 r=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=10))
 if kind=='Ridge':return [r]
 return [r,HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=10,random_state=42),make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RandomForestRegressor(n_estimators=40,max_depth=6,min_samples_leaf=10,random_state=42,n_jobs=2,max_features=.8))]
def predict(kind,X,y,tr,te):
 pp=[]
 for m in models(kind):m.fit(X.iloc[tr],y.iloc[tr]);pp.append(m.predict(X.iloc[te]))
 return np.mean(pp,axis=0)
def metric(y,p):return np.sqrt(mean_squared_error(y,p)),r2_score(y,p),mean_absolute_error(y,p),np.mean(np.abs((y-p)/y))*100 if np.all(y!=0) else np.nan
import os
_VAL={'original':([487,607,727,847],120),'1016':([496,626,756,886],130)}[os.environ.get('ETP_VALIDACAO','original')]
folds=[(np.arange(n),np.arange(n,n+_VAL[1])) for n in _VAL[0]];test=np.arange(1016,len(J));rows=[];features={}
for target in ['flow','energy']:
 base=['gap','sin','cos','dow_sin','dow_cos']+['prev_'+c for c in S]+[f'{target}_prev{l}' for l in [1,2,3,7]]+[f'{target}_avg{k}' for k in [7,30]]+[f'{target}_ewm'];y=J[target]
 for name,rain in scenarios.items():
  X=J[base+rain];features[target,name]=X
  for kind in ['Ridge','Ensemble']:
   va=np.array([metric(y.iloc[b],predict(kind,X,y,a,b)) for a,b in folds]);p=predict(kind,X,y,np.arange(1016),test);rows.append([target,kind,name,*va.mean(axis=0),*metric(y.iloc[test],p)])
 print('done',target,flush=True)
R=pd.DataFrame(rows,columns=['target','model','scenario','val_rmse','val_r2','val_mae','val_mape','test_rmse','test_r2','test_mae','test_mape']);R.to_csv(P/'chuva_resultados_modelos.csv',index=False);print(R.round(4).to_string(index=False))
monthly=[]
for target in ['flow','energy']:
 y=J[target];months=J.index[test].to_period('M')
 for kind in ['Ridge','Ensemble']:
  tab=R[(R.target==target)&(R.model==kind)];best=tab[tab.scenario!='A sem chuva'].sort_values('val_rmse').iloc[0].scenario;pp={}
  for name in ['A sem chuva',best]:
   X=features[target,name];p=[]
   for mo in months.unique():
    ids=test[months==mo];p.extend(predict(kind,X,y,np.arange(ids[0]),ids))
   pp[name]=np.array(p)
  yy=y.iloc[test].to_numpy();d=(yy-pp['A sem chuva'])**2-(yy-pp[best])**2;z=d-d.mean();n=len(d);v=z@z/n
  for lag in range(1,8):v+=2*(1-lag/8)*(z[lag:]@z[:-lag])/n
  pv=2*norm.sf(abs(d.mean()/np.sqrt(v/n))) if v>0 else np.nan
  for name,p in pp.items():monthly.append([target,kind,name,*metric(yy,p),pv if name==best else np.nan])
T=pd.DataFrame(monthly,columns=['target','model','scenario','rmse','r2','mae','mape','dm_hac_p_vs_baseline']);T.to_csv(P/'chuva_resultados_retreino_mensal.csv',index=False);print('MONTHLY\n',T.round(4).to_string(index=False))
rows=[]
for target in ['flow','energy']:
 base=[c for c in S if c not in ['Average Inflow','Average Outflow']] if target=='flow' else S
 for name,rain in [('sem chuva',[]),('original',['original']),('Bonbeach',['B']),('Moorabbin',['M'])]:
  X=J[base+rain];y=J[target];va=np.array([metric(y.iloc[b],predict('Ridge',X,y,a,b)) for a,b in folds]);p=predict('Ridge',X,y,np.arange(1016),test);rows.append([target,name,*va.mean(axis=0),*metric(y.iloc[test],p)])
U=pd.DataFrame(rows,columns=['target','scenario','val_rmse','val_r2','val_mae','val_mape','test_rmse','test_r2','test_mae','test_mape']);U.to_csv(P/'chuva_modelos_estaticos.csv',index=False);print('STATIC\n',U.round(4).to_string(index=False))
