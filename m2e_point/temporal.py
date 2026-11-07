import numpy as np
from . import temporal_utils as P20_UTIL
SCALES=P20_UTIL.P6_TGR_SCALES
KINDS=["current"]+[f"current_scale_{s:.2f}" for s in SCALES]+["prev_direct","prev_current_mean","linear"]

def candidate_matrix(cache,with_targets):
    """LORO-safe candidate features; no scene ID or held-out metadata is a feature."""
    sample_ids=[str(x) for x in cache['sample_ids']]
    links=P20_UTIL.build_temporal_links(sample_ids)
    id_to_index={s:i for i,s in enumerate(sample_ids)}
    kind_to_idx={k:i for i,k in enumerate(KINDS)}
    features=[];targets=[];rows=[]
    for i in range(len(sample_ids)):
        current=cache['pred_boxes'][i] if int(cache['has_pred'][i]) else np.zeros(4,dtype=np.float32)
        cur_geom=box_geom(current);base=cache['features'][i].astype(np.float32)
        for kind,box in P20_UTIL.candidate_boxes_from_links(cache,i,id_to_index,links,SCALES):
            valid=box is not None
            candidate=np.asarray(box if valid else np.zeros(4,dtype=np.float32),dtype=np.float32)
            geom=box_geom(candidate)
            kind_oh=np.zeros(len(KINDS),dtype=np.float32);kind_oh[kind_to_idx[kind]]=1
            features.append(np.concatenate([base,geom,geom-cur_geom,[float(valid)],kind_oh]).astype(np.float32))
            if with_targets:
                targets.append(P20_UTIL.numpy_iou(candidate,cache['gt_boxes'][i]))
            rows.append((i,kind,candidate,valid))
    return np.stack(features), (np.asarray(targets,dtype=np.float32) if with_targets else None), rows


def box_geom(box):
    b=np.asarray(box,dtype=np.float32)
    w=max(0.,float(b[2]-b[0]));h=max(0.,float(b[3]-b[1]))
    return np.asarray([b[0],b[1],b[2],b[3],w,h,w*h,w/max(h,1e-8)],dtype=np.float32)


def select(cache,model,margin):
    x,_,rows=candidate_matrix(cache,False)
    scores=np.clip(model.predict(x),0,1)
    groups={}
    for j,(i,_,_,_) in enumerate(rows):groups.setdefault(i,[]).append(j)
    boxes=[];ps=[];before=[];kinds=[]
    has_gt='gt_boxes' in cache
    for i in range(len(cache['sample_ids'])):
        g=groups[i];cj=next(j for j in g if rows[j][1]=='current')
        bj=max(g,key=lambda j:float(scores[j]))
        chosen=bj if float(scores[bj])>float(scores[cj])+margin else cj
        _,kind,box,valid=rows[chosen]
        if not valid:box=np.zeros(4,dtype=np.float32)
        boxes.append(box);ps.append(float(scores[chosen]))
        before.append(P20_UTIL.numpy_iou(box,cache['gt_boxes'][i]) if has_gt else 0.0)
        kinds.append(kind)
    return np.asarray(boxes,dtype=np.float32),np.asarray(ps,dtype=np.float32),np.asarray(before,dtype=np.float32),np.asarray(kinds)

