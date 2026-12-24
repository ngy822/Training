from pathlib import Path
import os, hashlib,json,sys
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np,torch
from models import height_jac
from predict import predict
torch.set_num_threads(2)
out=Path("checks")
out.mkdir(exist_ok=True)
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
summary=json.loads(Path("processed/summary.json").read_text(encoding="utf8"))
for item in summary["trials"]:
    name=Path(item["source"]).name
    assert sha(Path("raw")/name)==item["sha256"]
    if len(sys.argv)>1: assert sha(Path(sys.argv[1])/name)==item["sha256"]
def z(q):
    a,_,l=q.T
    x,h=a.cos()-.2,a.sin()+.225
    b=(x*x+h*h).sqrt()
    t=torch.atan2(h,x)-torch.acos((b*b+l*l-1)/(2*b*l))
    theta=torch.atan2(l*t.sin()-h,l*t.cos()-x)+np.arcsin(.105)
    return h+1.4*theta.sin()
results={}
errors=[]
for name in json.loads(Path("split.json").read_text())["test"]:
    f=Path("processed/full_rate")/name
    v=np.loadtxt(f,skiprows=1,delimiter=",")
    q=torch.tensor(v[::7,1:4])
    for j,jac in zip([0,2],height_jac(q)):
        step=torch.zeros_like(q)
        step[:,j]=1e-6
        err=(jac-(z(q+step)-z(q-step))/2e-6).abs().max().item()
        assert err<1e-7
        errors.append(err)
    ref=np.loadtxt(Path("T4/evaluation_test")/(name[:8]+".csv"),skiprows=1,delimiter=",")
    for mode,pt,start,cols in [("base","base",0,slice(7,10)),("reconstruct","combined",118,slice(16,19))]:
        dest=out/(mode+"_"+name[:8]+".csv")
        if not dest.exists():predict(mode,Path("best_model")/(pt+".pt"),f,dest)
        y=np.loadtxt(dest,skiprows=1,delimiter=",")
        np.testing.assert_allclose(y[:,-3:],ref[start:,cols],atol=.004,rtol=1e-5)
    r=ref[:,1:4]-ref[:,7:10]
    results[name[:8]]=np.sqrt(np.mean((r[118:]-r[108:-10])**2,axis=0)).tolist()
print("PASS 12 input files, checkpoint reload and independent window inference, Jacobian", max(errors))
print("10 ms constant residual baseline",results)
(out/"verification.json").write_text(json.dumps(dict(max_jac_error=max(errors),persistence_rmse=results,hashes_verified=12),indent=2))

