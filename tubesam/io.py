"""ACP 16-condition protocol: frozen image-class segmentation evaluation."""
import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

NAMES = {0:'Transverse',1:'Joint',2:'Sealed_transverse',3:'Longitudinal',4:'Lane_longitudinal',5:'Sealed_longitudial',6:'Block',7:'Alligator',8:'Pothole'}
PROMPTS = ('box','tube_i','tube_r','fuse2')
EXTS = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
SCHEMA = '''CREATE TABLE IF NOT EXISTS results (
 model TEXT NOT NULL, input TEXT NOT NULL, prompt TEXT NOT NULL, stem TEXT NOT NULL,
 class_id INTEGER NOT NULL, tp INTEGER NOT NULL, fp INTEGER NOT NULL, fn INTEGER NOT NULL,
 gt_pixels INTEGER NOT NULL, pred_pixels INTEGER NOT NULL, iou REAL, dice REAL,
 precision REAL, recall REAL, boundary_precision REAL, boundary_recall REAL,
 boundary_f1 REAL, encoding_s REAL NOT NULL, infer_s REAL NOT NULL, eval_s REAL NOT NULL,
 boxes_total INTEGER NOT NULL, boxes_failed INTEGER NOT NULL, status TEXT NOT NULL,
 PRIMARY KEY(model,input,prompt,stem,class_id));
 CREATE TABLE IF NOT EXISTS completed (model TEXT NOT NULL, input TEXT NOT NULL, stem TEXT NOT NULL,
 PRIMARY KEY(model,input,stem));
 CREATE TABLE IF NOT EXISTS errors (model TEXT, input TEXT, prompt TEXT, stem TEXT, box_index INTEGER, error TEXT);
 '''

def connect_db(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(str(path),timeout=30)
    con.execute('PRAGMA journal_mode=WAL')
    con.executescript(SCHEMA)
    return con

def image_index(root,modality):
    root=Path(root)
    if not root.is_dir(): raise FileNotFoundError(root)
    out={}
    # Only images in a modality-named folder, including nested split directories.
    for p in root.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in EXTS or p.parent.name.lower()!=modality:continue
        if p.stem in out:raise ValueError(f'DUPLICATE STEM {p.stem}: {out[p.stem]} and {p}')
        out[p.stem]=str(p)
    return out

def manifest_build(args):
    ii=image_index(args.intensity_dir,'intensity');rr=image_index(args.range_dir,'range')
    br=Path(args.bbox_dir);gr=Path(args.polygon_dir)
    if not br.is_dir() or not gr.is_dir():raise FileNotFoundError(f'bbox={br} polygon={gr}')
    stems=sorted(set(ii)|set(rr))
    good=[];bad=[]
    for s in stems:
        b=br/f'{s}.txt';g=gr/f'{s}.txt'
        err=[name for name,ok in [('intensity',s in ii),('range',s in rr),('bbox',b.exists()),('polygon',g.exists())] if not ok]
        if err:bad.append({'stem':s,'reason':','.join(err)})
        else:good.append({'stem':s,'intensity':ii[s],'range':rr[s],'bbox':str(b),'polygon':str(g)})
    out=Path(args.workdir);out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_text(json.dumps(good,indent=1,ensure_ascii=False),encoding='utf-8')
    with (out/'precheck_missing.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['stem','reason']);w.writeheader();w.writerows(bad)
    print(f'[PRECHECK] intensity={len(ii)} range={len(rr)} complete={len(good)} incomplete={len(bad)}',flush=True)
    if len(good)!=args.expected_images or bad:
        raise RuntimeError(f'Expected {args.expected_images} complete pairs; got {len(good)}; incomplete={len(bad)}. Check precheck_missing.csv. Override --expected-images only if intentional.')
    if args.full_scan:
        for j,r in enumerate(good,1):
            i=cv2.imread(r['intensity'],cv2.IMREAD_COLOR);rng=cv2.imread(r['range'],cv2.IMREAD_COLOR)
            if i is None or rng is None or i.shape!=rng.shape: raise RuntimeError(f'Image pair read/shape failure: {r["stem"]}')
            h,w=i.shape[:2];boxes=read_boxes(r['bbox'],w,h); polys=read_polys(r['polygon'],w,h)
            if not boxes: raise RuntimeError(f'No valid bbox: {r["stem"]}')
            if not polys: raise RuntimeError(f'No valid polygon: {r["stem"]}')
            if j%500==0:print(f'[FULL SCAN] {j}/{len(good)}',flush=True)
    return good

def read_boxes(path,w,h):
    result=[]
    for ln,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        t=line.split()
        if not t:continue
        if len(t)!=5:raise ValueError(f'{path}:{ln} bbox expected 5 values')
        c=int(t[0]);a=list(map(float,t[1:]));
        if c not in NAMES or not all(map(math.isfinite,a)):raise ValueError(f'{path}:{ln} bad bbox')
        xc,yc,bw,bh=a
        if min(a)<0 or max(a)>1.00001:raise ValueError(f'{path}:{ln} bbox expected normalized xywh')
        x1=max(0,min(w-1,(xc-bw/2)*w));y1=max(0,min(h-1,(yc-bh/2)*h))
        x2=max(0,min(w-1,(xc+bw/2)*w));y2=max(0,min(h-1,(yc+bh/2)*h))
        if x2<=x1 or y2<=y1: raise ValueError(f'{path}:{ln} invalid bbox')
        result.append((c,(x1,y1,x2,y2)))
    return result

def read_polys(path,w,h):
    result=defaultdict(list)
    for ln,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        t=line.split()
        if not t:continue
        if len(t)<7 or (len(t)-1)%2:raise ValueError(f'{path}:{ln} malformed polygon')
        c=int(t[0]);vals=np.array(list(map(float,t[1:])),dtype=np.float64)
        if c not in NAMES or not np.isfinite(vals).all() or vals.min()<0 or vals.max()>1.00001:
            raise ValueError(f'{path}:{ln} invalid polygon')
        pts=vals.reshape(-1,2)
        # Rasterization uses the original image pixel grid; clip rather than wrap.
        pts[:,0]=np.clip(np.rint(pts[:,0]*w),0,w-1)
        pts[:,1]=np.clip(np.rint(pts[:,1]*h),0,h-1)
        result[c].append(pts.astype(np.int32))
    return result

def gt_masks(polys,h,w):
    d={}
    for c,contours in polys.items():
        m=np.zeros((h,w),np.uint8)
        cv2.fillPoly(m,contours,1)
        d[c]=m.astype(bool)
    return d
