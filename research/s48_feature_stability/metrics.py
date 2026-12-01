"""Layer diagnostics on identical paired rows; no classifier/data loader."""
import numpy as np

def normalize_rows(x,epsilon=1e-12):
    x=np.asarray(x,dtype=np.float64);norm=np.linalg.norm(x,axis=1)
    if not np.isfinite(x).all() or np.any(norm<=epsilon):
        raise ValueError('Nonfinite or zero-norm feature rows: metric undefined; do not silently discard')
    return x/norm[:,None],norm

def effective_rank(x):
    singular=np.linalg.svd(x-x.mean(0),compute_uv=False);total=float(singular.sum())
    if total<=1e-10:return 0.
    p=singular[singular>0]/total
    return float(np.exp(-np.sum(p*np.log(p))))

def balanced_mean(values,labels,receivers):
    classes=np.unique(labels);rxs=np.unique(receivers);means=[]
    for rx in rxs:
        cells=[]
        for y in classes:
            mask=(labels==y)&(receivers==rx)
            if not mask.any():raise ValueError('Missing TX/RX cell; coverage must be resolved before paired comparison')
            cells.append(float(np.mean(values[mask])))
        means.append(float(np.mean(cells)))
    return float(np.mean(means))

def separation(x,labels,receivers):
    classes=np.unique(labels);rxs=np.unique(receivers)
    if len(classes)<2:raise ValueError('At least two TX classes required')
    centers=np.stack([np.mean([x[(labels==y)&(receivers==rx)].mean(0) for rx in rxs],axis=0) for y in classes])
    distances=np.sum((centers[:,None]-centers[None,:])**2,axis=-1)
    return float(distances[~np.eye(len(classes),dtype=bool)].mean())

def diagnostics(clean,perturbed,labels,receivers=None,epsilon=1e-10):
    a=np.asarray(clean);b=np.asarray(perturbed);labels=np.asarray(labels)
    if a.ndim!=2 or a.shape!=b.shape or len(labels)!=len(a):raise ValueError('Identical paired rows and feature dimensions required')
    rx=np.zeros(len(labels),dtype=int) if receivers is None else np.asarray(receivers)
    if len(rx)!=len(labels):raise ValueError('Receiver IDs must align with rows')
    x,nx=normalize_rows(a);z,nz=normalize_rows(b)
    drift=np.sum((z-x)**2,axis=1);d=balanced_mean(drift,labels,rx)
    between=separation(x,labels,rx);between_changed=separation(z,labels,rx)
    rank_clean=effective_rank(x);rank_perturbed=effective_rank(z)
    within=np.zeros(len(x));within_changed=np.zeros(len(x))
    for y in np.unique(labels):
        ids=labels==y
        mean=np.mean([x[ids&(rx==r)].mean(0) for r in np.unique(rx)],axis=0)
        mean_changed=np.mean([z[ids&(rx==r)].mean(0) for r in np.unique(rx)],axis=0)
        within[ids]=np.sum((x[ids]-mean)**2,axis=1);within_changed[ids]=np.sum((z[ids]-mean_changed)**2,axis=1)
    valid=bool(between>epsilon and rank_clean>1 and rank_perturbed>1)
    return dict(D=d,B_clean=between,B_perturbed=between_changed,R=d/between if between>epsilon else None,
        W_clean=balanced_mean(within,labels,rx),W_perturbed=balanced_mean(within_changed,labels,rx),
        effective_rank_clean=rank_clean,effective_rank_perturbed=rank_perturbed,
        feature_norm_clean_mean=float(nx.mean()),feature_norm_perturbed_mean=float(nz.mean()),
        diagnostic_noncollapse_gate=valid,rows=len(x),dimensions=x.shape[1],
        aggregation='Equal source RX weights and equal TX weights; paired rows; clean B denominator')

def accuracy_drop(clean_logits,perturbed_logits,labels,receivers=None):
    labels=np.asarray(labels);rx=np.zeros(len(labels),dtype=int) if receivers is None else np.asarray(receivers)
    clean_logits=np.asarray(clean_logits);perturbed_logits=np.asarray(perturbed_logits)
    if clean_logits.ndim!=2 or clean_logits.shape!=perturbed_logits.shape or len(labels)!=len(clean_logits):
        raise ValueError('Paired logits and labels must align')
    clean=balanced_mean(np.asarray(clean_logits).argmax(1)==labels,labels,rx)
    changed=balanced_mean(np.asarray(perturbed_logits).argmax(1)==labels,labels,rx)
    def f1(logits):
        prediction=logits.argmax(1);by_rx=[]
        for receiver in np.unique(rx):
            mask=rx==receiver;values=[]
            for y in range(logits.shape[1]):
                tp=np.sum((prediction[mask]==y)&(labels[mask]==y));fp=np.sum((prediction[mask]==y)&(labels[mask]!=y))
                fn=np.sum((prediction[mask]!=y)&(labels[mask]==y));den=2*tp+fp+fn
                values.append(float(2*tp/den) if den else 0.)
            by_rx.append(float(np.mean(values)))
        return float(np.mean(by_rx))
    clean_f1=f1(clean_logits);changed_f1=f1(perturbed_logits)
    return dict(clean_accuracy=clean,perturbed_accuracy=changed,drop_pp=100*(clean-changed),
                clean_macro_f1=clean_f1,perturbed_macro_f1=changed_f1,macro_f1_drop_pp=100*(clean_f1-changed_f1))
