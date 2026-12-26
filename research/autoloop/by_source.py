import numpy as np,sys,collections
z=np.load(sys.argv[1],allow_pickle=True)
thr=float(sys.argv[2]) if len(sys.argv)>2 else 0.55
for sp in ('val','test'):
    p=z[sp+'_mean'];y=z[sp+'_y'];s=z[sp+'_sources']
    pred=p.argmax(1);conf=p.max(1)
    for name,m in (('all',np.ones(len(y),bool)),('aslc',s=='asl_citizen'),('orig',s!='asl_citizen')):
        if m.sum()==0: continue
        a=m&(conf>=thr)
        print(sp,name,'n',m.sum(),'top1 %.3f'%(pred[m]==y[m]).mean(),'cov %.3f'%(a.sum()/m.sum()),'ans_acc %.3f'%((pred[a]==y[a]).mean() if a.sum() else 0))
    if sp=='test': print(collections.Counter(s.tolist()))
