"""Synthetic CPU checks; no dataset, checkpoint or Test evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from .model import M2EPointBaselineSegNet
from .scorer import ImportanceCNN,event_features
from .spatial import DualSpatialAdapter,sparse_hist
from .refiner import P20ProposalEdgeRefiner
from .dataset import MotionEvUAVDataset
from . import temporal
from .losses_and_metrics import detection_metrics

def main():
    torch.set_num_threads(1);torch.manual_seed(3407)
    points=torch.rand(2,64,4);imu=torch.zeros(2,10)
    base=M2EPointBaselineSegNet(k=8).eval()
    baseline=base(points,imu)["seg_logits"]
    assert baseline.shape==(2,64) and torch.isfinite(baseline).all()
    baseline.square().mean().backward()
    context=DualSpatialAdapter(base,ImportanceCNN()).eval()
    h2=torch.rand(2,20,16,16);h4=torch.rand(2,20,8,8)
    with torch.no_grad():
        actual=context(points,imu,h2,h4)["seg_logits"]
    assert torch.allclose(baseline.detach(),actual,atol=1e-6)
    model=P20ProposalEdgeRefiner(hidden=16).eval()
    boxes=torch.tensor([[.2,.2,.6,.6],[.1,.1,.5,.5]])
    refined=model(points,boxes)
    assert refined["refined_box"].shape==(2,4)
    assert torch.isfinite(refined["refined_box"]).all()
    assert bool(((refined["refined_box"]>=0)&(refined["refined_box"]<=1)).all())

    rng=np.random.default_rng(3407);n=256
    x=rng.integers(0,1280,n);y=rng.integers(0,720,n)
    t=np.arange(n,dtype=np.float64)*1000+1e15;p=rng.integers(0,2,n)
    dense,_,_=event_features(x,y,t,p,4)
    assert np.allclose(dense,sparse_hist(x,y,t,p,4),atol=1e-5)
    with TemporaryDirectory() as temp:
        root=Path(temp);ev=root/"synthetic_events_labeled.npz";im=root/"synthetic_imu.npz"
        np.savez(im,orientation=np.zeros(4),angular_velocity=np.zeros(3),linear_acceleration=np.zeros(3))
        def read(labels):
            np.savez(ev,cd_x=x,cd_y=y,cd_t=t,cd_p=p,point_label=labels)
            return MotionEvUAVDataset([str(ev)],[str(im)],sample_keys=["synthetic_000001"],
                num_points=64,random_sampling=False,seed=3407)[0]
        first=read(np.zeros(n));second=read(np.ones(n))
        assert torch.equal(first["sample_indices"],second["sample_indices"])
        assert torch.equal(first["points"],second["points"])
        idx=first["sample_indices"].numpy()
        assert np.allclose(first["points"][:,2].numpy(),(t[idx]-t.min())/(t.max()-t.min()))

    cache=dict(sample_ids=np.array(["synthetic_000001","synthetic_000002"]),
        pred_boxes=np.array([[.2,.2,.4,.4],[.22,.2,.42,.4]],dtype=np.float32),
        features=np.zeros((2,10),np.float32),has_pred=np.ones(2,np.uint8))
    features,targets,rows=temporal.candidate_matrix(cache,False)
    assert features.shape[0]==len(rows) and targets is None and np.isfinite(features).all()
    class ConstantRanker:
        def predict(self,features):return np.ones(len(features))*.5
    selected,scores,unused,kinds=temporal.select(cache,ConstantRanker(),.02)
    assert selected.shape==(2,4) and scores.shape==(2,) and np.all(unused==0)
    records=[dict(sample_id="synthetic",has_pred=True,pred_box=[.2,.2,.4,.4],score=.9,
        has_gt=True,gt_box=[.2,.2,.4,.4])]
    metrics=detection_metrics(records)
    assert abs(metrics["mAP50"]-1)<1e-6
    print("PASS: model, C2 identity, P20-E, histogram, label-free sampling, time normalization, TGR, metrics")
if __name__=="__main__":main()
