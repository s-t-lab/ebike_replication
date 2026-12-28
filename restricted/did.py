"""Callaway-Sant'Anna ATT (no covariates, not-yet-treated, varying base, unbalanced = repeated cross-sections), simple aggregation."""
import numpy as np
def did(g,t,y,pid,control='notyet'):
    Gs,gi=np.unique(g,return_inverse=True);T,ti=np.unique(t,return_inverse=True);P,pi=np.unique(pid,return_inverse=True)
    S=np.zeros((len(Gs),len(T)));N=S.copy();np.add.at(S,(gi,ti),y);np.add.at(N,(gi,ti),1)
    n=len(P);pg_i=np.zeros(n,int);pg_i[pi]=gi;pg=np.bincount(pg_i,minlength=len(Gs))/n
    K=[]
    for a in range(len(Gs)):
        if Gs[a]==0: continue
        b=np.where(T<Gs[a])[0]
        if len(b)==0: continue
        b=b[-1]
        for k in np.where(T>=Gs[a])[0]:
            c=np.array([i for i,h in enumerate(Gs) if h==0 or (control=='notyet' and h>T[k] and i!=a)])
            if min(N[a,k],N[a,b],N[c,k].sum(),N[c,b].sum())>0: K.append((a,k,b,c))
    den=sum(pg[a] for a,_,_,_ in K);A=np.zeros_like(S);B=np.zeros_like(S);att=0;cnt=np.zeros(len(Gs));sa=np.zeros(len(Gs))
    for a,k,b,c in K:
        w=pg[a]/den;v=0
        for s,rows,col in ((1,[a],k),(-1,[a],b),(-1,c,k),(1,c,b)):
            Np=N[rows,col].sum();m=S[rows,col].sum()/Np;v+=s*m;A[rows,col]+=w*s/Np;B[rows,col]+=w*s*m/Np
        att+=w*v;cnt[a]+=1;sa[a]+=v
    infl=np.bincount(pi,A[gi,ti]*y-B[gi,ti],minlength=n);contrib=np.bincount(pi,A[gi,ti]*y,minlength=n)
    # influence of the estimated cohort shares used as weights
    I=(pg_i[:,None]==np.arange(len(Gs)))-pg
    wif=(I@sa)/den-(I@cnt)*att/den
    infl=infl+wif/n
    return att,np.sqrt((infl**2).sum()),contrib,infl
