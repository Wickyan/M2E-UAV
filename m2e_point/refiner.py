import torch
from torch import nn
from torch.nn import functional as F
from . import losses_and_metrics as UTIL_MOD
KIND_NAMES=["current","current_scale_0.90","current_scale_0.94","current_scale_0.97",
"current_scale_1.03","current_scale_1.06","current_scale_1.10","prev_direct","prev_current_mean","linear"]

class P20ProposalEdgeRefiner(nn.Module):
    def __init__(self,hidden=128,residual_scale=.25,use_edge_band=True,edge_band_width=.2,use_meta=True):
        super().__init__(); self.residual_scale=float(residual_scale); self.use_edge_band=bool(use_edge_band)
        self.edge_band_width=float(edge_band_width); self.use_meta=bool(use_meta); self.num_kinds=len(KIND_NAMES)+1
        self.point_mlp=nn.Sequential(nn.Linear(11,hidden),nn.ReLU(inplace=True),nn.Linear(hidden,hidden),nn.ReLU(inplace=True),nn.Linear(hidden,hidden),nn.ReLU(inplace=True))
        pooled_dim=hidden*(8 if self.use_edge_band else 2); meta_dim=1+self.num_kinds if self.use_meta else 0
        self.head=nn.Sequential(nn.Linear(pooled_dim+8+meta_dim,hidden),nn.ReLU(inplace=True),nn.Linear(hidden,hidden),nn.ReLU(inplace=True))
        self.residual=nn.Linear(hidden,4); self.quality=nn.Linear(hidden,1)
    @staticmethod
    def masked_mean(feat,mask):
        w=mask.float().unsqueeze(-1); return (feat*w).sum(1)/w.sum(1).clamp_min(1.)
    def edge_pool(self,feat,x,y,x1,y1,x2,y2,left,right,top,bottom,inside):
        bw=self.edge_band_width; yn=(y>=y1-bw*(y2-y1).clamp_min(1e-4))&(y<=y2+bw*(y2-y1).clamp_min(1e-4))
        xn=(x>=x1-bw*(x2-x1).clamp_min(1e-4))&(x<=x2+bw*(x2-x1).clamp_min(1e-4))
        groups=[inside.bool(),(left.abs()<=bw)&yn,(right.abs()<=bw)&yn,(top.abs()<=bw)&xn,(bottom.abs()<=bw)&xn,(~inside.bool())&xn&yn]
        pooled=[self.masked_mean(feat,m) for m in groups]+[feat.max(1).values,feat.mean(1)]
        return torch.cat(pooled,1)
    def forward(self,points,proposal_box,proposal_score=None,proposal_kind_id=None):
        x,y,t,p=[points[:,:,i] for i in range(4)]; x1,y1,x2,y2=[proposal_box[:,i].unsqueeze(1) for i in range(4)]
        w=(x2-x1).clamp_min(1e-4); h=(y2-y1).clamp_min(1e-4); cx=.5*(x1+x2); cy=.5*(y1+y2)
        relx=(x-cx)/w; rely=(y-cy)/h; left=(x-x1)/w; right=(x2-x)/w; top=(y-y1)/h; bottom=(y2-y)/h
        inside=((x>=x1)&(x<=x2)&(y>=y1)&(y<=y2)).float()
        feat=self.point_mlp(torch.stack([x,y,t,p,relx,rely,left,right,top,bottom,inside],-1))
        pooled=self.edge_pool(feat,x,y,x1,y1,x2,y2,left,right,top,bottom,inside) if self.use_edge_band else torch.cat([feat.max(1).values,feat.mean(1)],1)
        geom=torch.cat([proposal_box,w,h,w*h,w/h],1); heads=[pooled,geom]
        if self.use_meta:
            if proposal_score is None: proposal_score=torch.zeros(proposal_box.shape[0],device=proposal_box.device)
            if proposal_kind_id is None: proposal_kind_id=torch.full((proposal_box.shape[0],),self.num_kinds-1,device=proposal_box.device,dtype=torch.long)
            onehot=F.one_hot(proposal_kind_id.clamp(0,self.num_kinds-1),num_classes=self.num_kinds).float()
            heads.append(torch.cat([proposal_score.unsqueeze(1),onehot],1))
        latent=self.head(torch.cat(heads,1)); raw=torch.tanh(self.residual(latent)); scale=torch.cat([w,h,w,h],1)*self.residual_scale
        return {'refined_box':UTIL_MOD.sanitize_boxes(proposal_box+raw*scale),'quality_logits':self.quality(latent).squeeze(1),'raw_residual':raw}


def compute_loss(outputs,batch,prop,args):
    gt=batch['gt_box'].float(); valid=prop['proposal_valid']&(batch['has_object']>.5); refined=outputs['refined_box']
    if not valid.any():
        z=refined.sum()*0.; return z,{'box':0.,'quality':0.,'identity':0.,'valid':0}
    box=UTIL_MOD.giou_loss(refined[valid],gt[valid])+F.smooth_l1_loss(refined[valid],gt[valid])
    quality_target=UTIL_MOD.aligned_box_iou(refined,gt).detach().clamp(0,1)
    quality=F.binary_cross_entropy_with_logits(outputs['quality_logits'][valid],quality_target[valid])
    identity=F.smooth_l1_loss(refined[valid],prop['proposal_box'][valid])
    total=args.box_weight*box+args.quality_weight*quality+args.identity_weight*identity
    return total,{'box':float(box.detach()),'quality':float(quality.detach()),'identity':float(identity.detach()),'valid':int(valid.sum())}

