import cv2
import numpy as np

def boundary_scores(pred,gt,tol=2):
    # Symmetric tolerance BF1: both sides use the same pixel-radius disk.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*tol+1,2*tol+1))
    p=pred.astype(np.uint8);g=gt.astype(np.uint8)
    ep=p^cv2.erode(p,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    eg=g^cv2.erode(g,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    npix=int(ep.sum());ngix=int(eg.sum())
    if npix==0 and ngix==0:return None,None,None
    if npix==0 or ngix==0:return 0.,0.,0.
    mdg=cv2.dilate(eg,kernel);mdp=cv2.dilate(ep,kernel)
    bp=float(np.count_nonzero(ep & mdg))/npix
    br=float(np.count_nonzero(eg & mdp))/ngix
    return bp,br,(2*bp*br/(bp+br) if bp+br else 0.)

def evaluate(pred,gt,tol=2):
    tp=int(np.count_nonzero(pred & gt));fp=int(np.count_nonzero(pred & ~gt));fn=int(np.count_nonzero(~pred & gt))
    union=tp+fp+fn
    iou=tp/union if union else None
    den=2*tp+fp+fn
    dice=2*tp/den if den else None
    precision=tp/(tp+fp) if tp+fp else (0. if fn else None)
    recall=tp/(tp+fn) if tp+fn else None
    bp,br,bf=boundary_scores(pred,gt,tol)
    return dict(tp=tp,fp=fp,fn=fn,gt_pixels=tp+fn,pred_pixels=tp+fp,
                iou=iou,dice=dice,precision=precision,recall=recall,
                boundary_precision=bp,boundary_recall=br,boundary_f1=bf)
