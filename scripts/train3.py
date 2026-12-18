"""Model selection uses only dev, never evaluation labels."""
from improve import refs
from pipeline import load,np
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
import json,sys

def inputs():
    x,bb=load()
    z=np.load('cache/layout.npy')
    strokes=np.load('cache/strokes.npy')
    return [x,z,strokes[:,1:]],bb,strokes[:,0]

def train():
    features,_,_=inputs()
    extra,y=np.vstack([np.loadtxt('annotations/layout_labels.txt',dtype=int)[:160],np.loadtxt('annotations/extra.txt',dtype=int)]).T
    pos=set(map(int,open('annotations/train_ids.txt').read().split()))
    ids=np.r_[np.arange(200),extra]
    dev=refs('dev')
    assert set(ids).isdisjoint(dev) and len(set(ids))==480
    models=[]
    for pair in (False,True):
        idx=extra if pair else ids
        labels=(y==2) if pair else np.r_[[i in pos for i in range(200)],y>0]
        truth=[len(b)==2 if pair else len(b)>0 for b in dev.values()]
        for x in features:
            model=ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=310)
            model.fit(x[idx],labels)
            models.append(model)
    joblib.dump(models,'results/v3.joblib',compress=3)
    p,q=score(features)
    for mode,values in enumerate((p,q)):
        truth=[len(b)==2 if mode else len(b)>0 for b in dev.values()]
        for weights in ([1,1,1],[1,1,0],[1,2,1],[0,1,1],[0,1,0]):
            prob=np.average(values[:,list(dev)],axis=0,weights=weights)
            print(mode,weights,[round(f1_score(truth,prob>=t),3) for t in [.35,.4,.45,.5,.55,.6]])
def score(features):
    return np.array([m.predict_proba(x)[:,1] for m,x in zip(joblib.load('results/v3.joblib'),features*2)]).reshape(2,3,-1)
if __name__=='__main__':train()
