from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import warnings,sys
P=Path(__file__).resolve().parent; sys.path.insert(0,str(P/'resultados'))
import comparacao_etp_protocolo as cp
f=P/'figuras'; r=P/'resultados'; cut=pd.Timestamp('2018-01-01')
dates=cp.dates; y=pd.Series(cp.y,index=dates); n=1016
R=pd.read_csv(r/'etp_previsoes_comparaveis.csv',parse_dates=['date'])
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180,'savefig.dpi':240})
blue='#22578a';red='#b54837';gray='0.55'
def save(fig,name,pasta=None):fig.tight_layout();fig.savefig((pasta or f)/name,bbox_inches='tight');plt.close(fig)
def base(ax):
 ax.axvline(cut,color='0.25',ls='--',lw=.9);ax.set_ylabel('MWh/dia');ax.grid(axis='y',alpha=.17);ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
def fit_ar(series,exog,order):
 train=series.index<cut; kw=dict(order=order,trend='c',enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=True)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore'); mod=SARIMAX(series.loc[train]/100,exog=exog.loc[train],**kw);res=mod.fit(disp=False,maxiter=150)
  if not res.mle_retvals['converged']:res=mod.fit(start_params=res.params,disp=False,maxiter=250)
  fil=SARIMAX(series/100,exog=exog,**kw).filter(res.params)
 print(order,'converged',res.mle_retvals['converged'],flush=True)
 return pd.Series(np.asarray(fil.fittedvalues)*100,index=series.index),bool(res.mle_retvals['converged'])
trainfits={}
X=cp.F[cp.H+cp.CAL].to_numpy();model=cp.models('ridge')[0];model.fit(X[1:n],cp.y[1:n]);trainfits['Ridge historico']=pd.Series(model.predict(X[1:n]),index=dates[1:n])
X=cp.F[cp.CAL].to_numpy();z=SimpleImputer(strategy='median').fit(X[:n]).transform(X);z=StandardScaler().fit(z[:n]).transform(z);fit,conv=fit_ar(y,pd.DataFrame(z,index=dates),(1,0,2));trainfits['ARMAX(1,2) calendario']=fit.iloc[1:n]
rows=[]; fits=[]
fig,axs=plt.subplots(2,1,figsize=(7.1,4.1),sharex=True,sharey=True)
for ax,(name,label) in zip(axs,[('Ridge historico','(a) Ridge — histórico e calendário'),('ARMAX(1,2) calendario','(b) ARMAX(1,2) — calendário')]):
 a=trainfits[name];b=R[(R.model==name)&(R.part=='test')].set_index('date').pred.sort_index();v=R[(R.model==name)&(R.part!='test')].set_index('date').pred.sort_index()
 ax.plot(y.index,y,color=gray,lw=.6,label='Observado');ax.plot(a.index,a,color=blue,lw=.75,label='Ajuste no treino');ax.plot(b.index,b,color=red,lw=.8,label='Previsão no teste');base(ax);ax.set_title(label,loc='left');ax.legend(loc='upper right',ncol=3,fontsize=7,frameon=False)
 for part,pred in [('ajuste',a),('validação fora da amostra (agregada)',v),('teste',b)]:
  real=y.reindex(pred.index);rows.append([name,part,len(pred),mean_squared_error(real,pred)**.5,r2_score(real,pred)])
  if part=='ajuste':fits.append(pd.DataFrame({'modelo':name,'real':real,'pred':pred}))
save(fig,'ajuste_teste_padronizado.png');pd.DataFrame(rows,columns=['modelo','etapa','n','RMSE','R2']).to_csv(r/'ajuste_teste_visual.csv',index=False);pd.concat(fits).rename_axis('date').to_csv(r/'ajustes_treino_visual.csv')
fig,axs=plt.subplots(2,1,figsize=(7.1,3.5),sharex=True,sharey=True)
for ax,(name,label) in zip(axs,[('Ridge historico','(a) Ridge'),('ARMAX(1,2) calendario','(b) ARMAX calendário')]):
 v=R[(R.model==name)&(R.part!='test')].set_index('date').pred.sort_index();b=R[(R.model==name)&(R.part=='test')].set_index('date').pred.sort_index();ax.plot(y.loc[v.index.min():],color=gray,lw=.6,label='Observado');ax.plot(v,color=blue,lw=.8,label='Validação');ax.plot(b,color=red,lw=.8,label='Teste');base(ax);ax.set_title(label,loc='left');ax.legend(loc='upper right',ncol=3,fontsize=7,frameon=False)
save(fig,'validacao_teste_padronizado.png',pasta=P/'suplementar')
# Apply causal filters to archived Ridge forecasts. Compare on identical dates within test.
full=y.reindex(pd.date_range(y.index.min(),y.index.max(),freq='D'));test=R[(R.model=='Ridge historico')&(R.part=='test')].set_index('date').pred.sort_index();p=test.reindex(full.index);obs=full;filrows=[];metric=[]
fig,axs=plt.subplots(3,1,figsize=(7.1,4.8),sharex=True)
for w in [2,3,5,7,30]:
 measured=obs.rolling(w,min_periods=1).mean();post=p.rolling(w,min_periods=1).mean();s=obs.shift(1).rolling(w-1,min_periods=1).sum().fillna(0);c=obs.shift(1).rolling(w-1,min_periods=1).count().fillna(0);hybrid=(s+p)/(c+1);persist=(s+obs.ffill().shift(1))/(c+1)
 idx=test.index[test.index>=cut+pd.Timedelta(days=w-1)];tbl=pd.DataFrame({'observado':measured,'pos_filtro':post,'historico_previsao':hybrid,'persistencia':persist}).loc[idx].dropna()
 for k in ['pos_filtro','historico_previsao','persistencia']:metric.append([w,k,len(tbl),mean_squared_error(tbl.observado,tbl[k])**.5,r2_score(tbl.observado,tbl[k])])
 tbl['janela']=w;filrows.append(tbl)
 if w in [2,7,30]:
  ax=axs[[2,7,30].index(w)];ax.plot(tbl.index,tbl.observado,color=gray,lw=1.15,label='Média observada');ax.plot(tbl.index,tbl.pos_filtro,color=blue,lw=.9,label='Pós-filtro das previsões');ax.plot(tbl.index,tbl.historico_previsao,color=red,lw=.9,label='Histórico + previsão');ax.set_title(f'Janela de {w} dias corridos',loc='left');ax.set_ylabel('MWh/dia');ax.grid(axis='y',alpha=.17)
  if w==2:ax.legend(loc='upper right',ncol=3,fontsize=7,frameon=False)
axs[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3));axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'));save(fig,'filtros_ridge.png',pasta=P/'suplementar');pd.concat(filrows).rename_axis('date').to_csv(r/'filtros_ridge_previsoes.csv');pd.DataFrame(metric,columns=['janela','metodo','n','RMSE','R2']).to_csv(r/'filtros_ridge_metricas.csv',index=False)
# Re-estimate documented direct-filter models, parameters fixed after 2017; no ranking change.
idx=full.index;tt=(idx-idx[0]).days.to_numpy();exog=pd.DataFrame({f'{typ}{j}':fn(2*np.pi*j*tt/365.2425) for j in [1,2] for typ,fn in [('sin',np.sin),('cos',np.cos)]},index=idx)
fig,axs=plt.subplots(3,1,figsize=(7.1,4.8),sharex=True);metrics=[];direct=[]
for w in [2,3,5,7,30]:
 target=full.rolling(w,min_periods=1).mean();series=target.where(full.notna()) if w<30 else target;order=(2,0,1) if w in [2,7,30] else (2,0,0)
 pred,conv=fit_ar(series,exog,order);valid=series.notna()&full.notna();fit=pred.where(valid);yshow=target.where(full.notna());ids=test.index[test.index>=cut+pd.Timedelta(days=w-1)];metrics.append([w,str(order),len(ids),mean_squared_error(target.loc[ids],pred.loc[ids])**.5,r2_score(target.loc[ids],pred.loc[ids]),conv]);direct.append(pd.DataFrame({'janela':w,'observado':yshow,'previsto':fit}).dropna())
 if w in [2,7,30]:
  ax=axs[[2,7,30].index(w)];ax.plot(yshow.dropna(),color=gray,lw=.7,label='Média observada');ax.plot(fit.loc[fit.index<cut].dropna(),color=blue,lw=.75,label='Ajuste no treino');ax.plot(fit.loc[fit.index>=cut].dropna(),color=red,lw=.85,label='Previsão no teste');base(ax);ax.set_title(f'Média móvel de {w} dias — ARMA(2,1) + Fourier',loc='left');
  if w==2:ax.legend(loc='upper right',ncol=3,fontsize=7,frameon=False)
save(fig,'filtros_diretos_reestimados.png',pasta=P/'suplementar');pd.DataFrame(metrics,columns=['janela','ordem','n','RMSE','R2','convergiu']).to_csv(r/'filtros_diretos_reestimados.csv',index=False);pd.concat(direct).rename_axis('date').to_csv(r/'filtros_diretos_previsoes.csv');print('DONE')
