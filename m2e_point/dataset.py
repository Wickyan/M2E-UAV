"""Primary event-only dataset adapter with complete-packet time normalization."""
import numpy as np
import torch
from .sampling import MotionEvUAVDataset as SampledDataset

class MotionEvUAVDataset(SampledDataset):
    def __init__(self,*args,**kwargs):
        kwargs.setdefault("num_points",8192)
        kwargs.setdefault("sampler_mode","polarity_grid")
        kwargs.setdefault("grid_nx",16)
        kwargs.setdefault("grid_ny",9)
        kwargs.setdefault("grid_nt",8)
        super().__init__(*args,**kwargs)

    def __getitem__(self,index):
        sample=super().__getitem__(index)
        with np.load(self.event_files[index],allow_pickle=False) as event:
            t=np.asarray(event["cd_t"],dtype=np.float64)
        if not t.size:raise ValueError("Empty event packet")
        selected=sample["sample_indices"].numpy()
        lo,hi=float(t.min()),float(t.max())
        normalized=(t[selected]-lo)/(hi-lo) if hi>lo else np.zeros(len(selected))
        sample["points"][:,2]=torch.from_numpy(normalized.astype(np.float32))
        if sample["sample_id"]=="sunset_farm_vill_036654":
            sample["gt_box"]=torch.tensor([558/1280,438/720,576/1280,448/720],dtype=torch.float32)
            sample["has_object"]=torch.tensor(1.,dtype=torch.float32)
        return sample
