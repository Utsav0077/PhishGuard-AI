"""Reproducible offline benchmark; never visits websites."""
from pathlib import Path
import hashlib, json, platform, sys, time
import numpy as np
import pandas as pd
import scipy
from scipy.io import arff
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'phishing.arff'
OUT = ROOT / 'results'
SEED = 42

def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.DataFrame(arff.loadarff(DATA)[0]).astype(int)
    features = raw.columns.drop('Result').tolist()
    assert set(raw.Result.unique()) == {-1, 1}
    assert not raw.isna().any().any()
    # Remove every feature vector with conflicting labels; retain one record per remaining vector.
    conflict = raw.groupby(features, sort=False)['Result'].transform('nunique') > 1
    consistent = raw.loc[~conflict]
    clean = consistent.drop_duplicates(subset=features).copy()
    X = clean[features]
    y = (clean.Result == -1).astype(int)  # phishing is positive
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    assert not set(map(tuple, Xtr.to_numpy())) & set(map(tuple, Xte.to_numpy()))
    def lr(): return LogisticRegression(max_iter=2000, random_state=SEED)
    def dt(): return DecisionTreeClassifier(random_state=SEED)
    def rf(): return RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)
    models = {'Logistic regression':lr(), 'Decision tree':dt(), 'Random forest':rf(),
              'Soft-voting ensemble':VotingClassifier([('lr',lr()),('dt',dt()),('rf',rf())],voting='soft')}
    meta = dict(source='https://archive.ics.uci.edu/dataset/327/phishing+websites',sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                original_rows=len(raw), features=len(features), original_phishing=int((raw.Result==-1).sum()),
                conflict_rows=int(conflict.sum()), repeated_consistent_rows=len(consistent)-len(clean),
                unique_rows=len(clean), train=len(Xtr), test=len(Xte), train_phishing=int(ytr.sum()), test_phishing=int(yte.sum()),
                seed=SEED, python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__, platform=platform.platform())
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
    rows=[]; curves={}; cms={}; preds=pd.DataFrame({'source_row':Xte.index,'phishing':yte.values})
    for name,m in models.items():
        m.fit(Xtr,ytr)
        prob=m.predict_proba(Xte)[:,1]
        pred=m.predict(Xte)
        tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
        rows.append(dict(model=name,accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred),recall=recall_score(yte,pred),f1=f1_score(yte,pred),roc_auc=roc_auc_score(yte,prob),fpr=fp/(fp+tn),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
        curves[name]=roc_curve(yte,prob)[:2]
        cms[name]=np.array([[tn,fp],[fn,tp]])
        preds[name+' probability']=prob
        preds[name+' prediction']=pred
    metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'metrics.csv',index=False); preds.to_csv(OUT/'test_predictions.csv',index=False)
    # Prespecified ensemble: global held-out permutation importance, no tuning.
    imp=permutation_importance(models['Soft-voting ensemble'], Xte,yte, scoring='f1', n_repeats=10,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'feature':features,'mean_f1_drop':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean_f1_drop',ascending=False)
    importance.to_csv(OUT/'permutation_importance.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7,3.5))
    names=['LR','DT','RF','Voting']
    x=np.arange(4); w=.19
    for i,k in enumerate(['accuracy','precision','recall','f1']):
        ax.bar(x+(i-1.5)*w,metrics[k]*100,w,label=k.capitalize())
    ax.set_xticks(x,names); ax.set_ylim(0,108); ax.set_ylabel('Held-out score (%)'); ax.legend(ncol=4,loc='lower center',fontsize=9)
    fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,4))
    for i,(name,(fpr,tpr)) in enumerate(curves.items()): ax.plot(fpr,tpr,label=f"{names[i]} (AUC {metrics.iloc[i].roc_auc:.3f})")
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False-positive rate',ylabel='True-positive rate',xlim=(0,1),ylim=(0,1.02)); ax.legend(loc='lower right',fontsize=9); fig.tight_layout(); fig.savefig(OUT/'roc.png',dpi=220); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(6.8,6))
    mx=max(c.max() for c in cms.values())
    for name,ax in zip(cms,axs.flat):
        c=cms[name]; ax.imshow(c,cmap='Blues',vmin=0,vmax=mx)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(c[i,j]),ha='center',va='center',color='white' if c[i,j]>mx*.55 else 'black')
        ax.set_xticks([0,1],['Legit','Phish']); ax.set_yticks([0,1],['Legit','Phish']); ax.set_title(name,fontsize=10); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    fig.tight_layout(); fig.savefig(OUT/'confusion.png',dpi=220); plt.close(fig)
    top=importance.head(8).iloc[::-1]; fig,ax=plt.subplots(figsize=(7,3.5))
    ax.barh(top.feature,top.mean_f1_drop,xerr=top.sd,color='#366c91',capsize=3)
    ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Mean decrease in held-out F1 (10 permutations)'); fig.tight_layout(); fig.savefig(OUT/'importance.png',dpi=220); plt.close(fig)
    print(json.dumps(meta,indent=2)); print(metrics.to_string(index=False)); print(importance.head(8).to_string(index=False))
if __name__=='__main__': main()
