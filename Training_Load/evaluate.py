"""Evaluate frozen models on complete trajectories. No parameter updates."""
from experiment import *
from models import ResidualTCN, height_jac
from torch.func import vmap
import hashlib, scipy
@torch.no_grad()
def evaluate(b,t,split):
    path=Path(t)/('evaluation_'+split)
    path.mkdir(exist_ok=True)
    ref=torch.load('unloaded/base.pt',map_location='cpu',weights_only=True)
    original=BasePINN.from_config(ref['config'])
    original.load_state_dict(ref['base'])
    base=torch.load(b+'/base.pt',map_location='cpu',weights_only=True)
    ck=torch.load(t+'/combined.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(a,ck['base'][k]) for k,a in base['base'].items())
    m=BasePINN.from_config(ck['config']).eval()
    m.load_state_dict(ck['base'])
    net=ResidualTCN().eval()
    net.load_state_dict(ck['rc'])
    stats=ck['stats']
    width=ck['config']['window']
    lag=stats.get("lag",0)
    report=dict(base=b,tcn=t,split=split,lag=lag,torch=str(torch.__version__),scipy=scipy.__version__,numpy=np.__version__)
    if hasattr(m,'arm'):
        report['arm']=m.arm.tolist()
    collected=[]
    for name,(x,y) in zip(groups[split],trials(split,1)):
        q,v,a=x.chunk(3,1)
        pred=train.batched(m,x,'cpu')
        old=train.batched(original,x,'cpu')
        L,g=vmap(m.rigid.factors)(q)[1]
        M=L@L.mT+torch.eye(3)
        eig=torch.linalg.eigvalsh(M)
        if hasattr(m,'terms'):
            g+=m.payload(q)
            _,f=m.terms(x)
        else:
            f=m.friction(v)
        assert (eig>0).all() and (f*v>=0).all()
        z=train.tcn_features(x,y,pred,lag)
        norm=((z-stats['x_mean'])/stats['x_scale']).T.contiguous()[None]
        freq=torch.cat((net.low(norm),net.high(norm)),1).transpose(1,2)[0,width-1:]
        check=net(train.windows(z,stats,width)[::113])
        torch.testing.assert_close(check,freq[::113],atol=.0001,rtol=.0001)
        lo,hi=(freq*stats['y_scale']+stats['y_mean']).chunk(2,1)
        rec=pred[width-1:]+lo+hi
        assert torch.isfinite(rec).all()
        vals=(old,pred,y,pred[width-1:],rec,y[width-1:])
        collected.append(vals)
        r=report[name[:8]]=score(*vals)
        r.update(eigen_min=eig.min().item(),condition_max=(eig[:,-1]/eig[:,0]).max().item(),friction_power_min=(f*v).min().item())
        print(name[:8], 'base R2',np.round(r['pinn']['r2'],4),'TCN R2',np.round(r['tcn']['r2'],4))
        times=np.loadtxt(data/name,delimiter=',',skiprows=1,usecols=0)
        cols=['time_s']+[k+'_'+j for k in ('measured','unloaded','pinn','gravity','friction','tcn') for j in ['AC_Nm','AF_Nm','BD_N']]
        np.savetxt(path/(name[:8]+'.csv'),np.column_stack([times,y,old,pred,g,f,np.vstack([np.full((width-1,3),np.nan),rec])]),delimiter=',',header=','.join(cols),comments='',fmt='%.10g')
    r=report['pooled']=score(*(torch.cat(col) for col in zip(*collected)))
    for k,item in r.items():
        print(k,*[np.round(item[j],4) for j in ['rmse','r2','nrmse']])
    low=np.min([v['pinn']['r2'] for k,v in report.items() if k.startswith('trial')],0)
    report['min_trial_r2']=low.tolist()
    p,c,align=r['pinn'],r['tcn'],r['aligned']
    report['passed']={axis:bool(p['r2'][i]>=.90 and p['nrmse'][i]<=10 and low[i]>=.8 and c['r2'][i]>=.95 and c['nrmse'][i]<=7 and c['rmse'][i]<align['rmse'][i]) for i,axis in enumerate(['AC','AF','BD'])}
    print(report['passed'])
    dump(path/'scores.json',report)

def score(old,p,y,align,rec,target):
    return dict(unloaded=metrics(old,y),pinn=metrics(p,y),aligned=metrics(align,target),tcn=metrics(rec,target))

if __name__=='__main__':
    for group in sys.argv[3:]:
        evaluate(sys.argv[1],sys.argv[2],group)

