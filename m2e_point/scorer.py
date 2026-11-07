import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def event_features(x,y,t,p,binpx):
    w=1280//binpx;h=720//binpx
    if len(x)==0:raise ValueError("empty packet")
    lo,hi=float(t.min()),float(t.max())
    tnorm=(t-lo)/(hi-lo) if hi>lo else np.zeros_like(t)
    tb=np.minimum((tnorm*10).astype(np.int32),9)
    xbin=np.clip(x//binpx,0,w-1);ybin=np.clip(y//binpx,0,h-1)
    group=(p>0).astype(np.int32)*10+tb
    ids=(group*h+ybin)*w+xbin
    hist=np.bincount(ids,minlength=20*h*w).reshape(20,h,w).astype(np.float32)
    img=np.log1p(hist)
    # Per-channel mean/scale (do not read labels)
    img/=np.maximum(np.sqrt((img**2).mean(axis=(1,2),keepdims=True)),.2)
    return img, xbin,ybin


class ImportanceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(20,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(inplace=True),
            nn.Conv2d(32,32,3,padding=1,groups=32),
            nn.Conv2d(32,32,1),nn.GroupNorm(8,32),nn.SiLU(inplace=True),
            nn.Conv2d(32,32,5,padding=2,groups=32),
            nn.Conv2d(32,16,1),nn.SiLU(inplace=True),nn.Conv2d(16,1,1))
    def forward(self,x):return self.net(x)


def loss_fn(logit,y,mode):
    # Large class imbalance: object cells are a very small part of the packet.
    bce=F.binary_cross_entropy_with_logits(logit,y,reduction="none")
    if mode=="bce":
        return (bce*(1+100*y)).mean()
    if mode=="focal_dice":
        p=logit.sigmoid().detach()
        foc=((1-p)*y+p*(1-y)).pow(2.)
        bce=(bce*foc*(1+150*y)).mean()
    else:
        bce=(bce*(1+75*y)).mean()
    pp=logit.sigmoid()
    inter=(pp*y).sum(dim=(1,2,3))
    dice=(1-(2*inter+1)/(pp.sum(dim=(1,2,3))+y.sum(dim=(1,2,3))+1)).mean()
    return bce+dice

