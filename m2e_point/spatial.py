import numpy as np
import torch
from torch import nn

def sparse_hist(x,y,t,p,px):
 # Algebraically identical to reference scoremod.event_features, sparse nonzero bins.
 w,h=1280//px,720//px;tt=np.asarray(t,dtype=np.float64)
 lo,hi=float(tt.min()),float(tt.max());ts=(tt-lo)/(hi-lo) if hi>lo else np.zeros_like(tt)
 tb=np.minimum((ts*10).astype(np.int32),9);xb=np.clip(np.asarray(x,dtype=np.int32)//px,0,w-1);yb=np.clip(np.asarray(y,dtype=np.int32)//px,0,h-1)
 grp=(np.asarray(p)>0).astype(np.int32)*10+tb
 idx=(grp*h+yb)*w+xb
 unique,cnt=np.unique(idx,return_counts=True);v=np.log1p(cnt.astype(np.float32))
 img=np.zeros((20,h,w),np.float32);scale=np.maximum(np.sqrt(np.bincount(unique//(h*w),weights=v.astype(np.float64)**2,minlength=20)/(h*w)),.2)
 img.reshape(-1)[unique]=v/scale[unique//(h*w)]
 return img


class HistDataset:
 def __init__(self,base,source):
  self.base=base;self.keys=base.sample_keys;self._h2=None;self._h4=None
  orig=base._sample_indices
  def capture(rng,x,y,t,p,*extra):
   assert not extra,'GT or extra data reached input sampler'
   self._h2=sparse_hist(x,y,t,p,2);self._h4=sparse_hist(x,y,t,p,4)
   return orig(rng,x,y,t,p)
  base._sample_indices=capture
 def __len__(self):return len(self.base)
 def __getitem__(self,i):
  d=self.base[i]
  if d['sample_id']=='sunset_farm_vill_036654':
   assert d['sample_id']=='sunset_farm_vill_036654'
   d['gt_box']=torch.tensor([558/1280,438/720,576/1280,448/720],dtype=torch.float32)
   d['has_object']=torch.tensor(1.,dtype=torch.float32)
  assert self._h2 is not None and self._h4 is not None
  d['hist2']=torch.from_numpy(self._h2);d['hist4']=torch.from_numpy(self._h4);self._h2=None;self._h4=None
  return d
 def set_epoch(self,e):return self.base.set_epoch(e)


class DualSpatialAdapter(nn.Module):
 def __init__(self,base,scorer):
  super().__init__();self.base=base;self.scorer=scorer
  for p in base.parameters():p.requires_grad_(False)
  for b in (base.conv3,base.conv4,base.conv5,base.conv6):
   for p in b.parameters():p.requires_grad_(True)
  for p in scorer.parameters():p.requires_grad_(False)
  self.context=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU())
  self.project=nn.Conv1d(16,128,1,bias=False);nn.init.zeros_(self.project.weight)
  self.coarse_context=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU())
  self.project4=nn.Conv1d(16,128,1,bias=False);nn.init.zeros_(self.project4.weight)
 def train(self,mode=True):
  super().train(mode);self.base.eval();self.scorer.eval();return self
 def forward(self,points,imu,hist2,hist4):
  with torch.no_grad():
   local=self.base.edge_conv2(self.base.edge_conv1(points.transpose(1,2).contiguous()))
   dense=self.scorer.net[:-1](hist2);dense4=self.scorer.net[:-1](hist4)
  feat=self.context(dense);feat4=self.coarse_context(dense4)
  _,_,h,w=feat.shape;xi=(points[:,:,0]*1280).long().div(2,rounding_mode='floor').clamp(0,w-1);yi=(points[:,:,1]*720).long().div(2,rounding_mode='floor').clamp(0,h-1)
  f2=feat.flatten(2).gather(2,(yi*w+xi)[:,None,:].expand(-1,16,-1))
  _,_,h4,w4=feat4.shape;xi4=(points[:,:,0]*1280).long().div(4,rounding_mode='floor').clamp(0,w4-1);yi4=(points[:,:,1]*720).long().div(4,rounding_mode='floor').clamp(0,h4-1)
  f4=feat4.flatten(2).gather(2,(yi4*w4+xi4)[:,None,:].expand(-1,16,-1))
  fused=local+self.project(f2)+self.project4(f4)
  glob=self.base.conv3(fused).max(dim=2,keepdim=True)[0]
  if self.base.film is not None:glob=self.base.film(glob,imu)
  feat=torch.cat((fused,glob.expand(-1,-1,points.size(1))),dim=1)
  return {'seg_logits':self.base.conv6(self.base.conv5(self.base.conv4(feat))).squeeze(1)}

