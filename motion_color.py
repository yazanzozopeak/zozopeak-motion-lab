"""Render directional optical-flow arrows on a local video."""
import argparse
import csv
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

# OpenCV colors are blue, green, red.
COLORS = {"UP": (70,75,255), "DOWN": (255,164,50), "RIGHT": (108,246,70), "LEFT": (40,220,255)}
VECTORS = {"UP": (0,-1), "DOWN": (0,1), "RIGHT": (1,0), "LEFT": (-1,0)}

def direction(dx, dy):
    if abs(dx) >= abs(dy):
        return "RIGHT" if dx >= 0 else "LEFT"
    return "DOWN" if dy >= 0 else "UP"

def render_legend(frame):
    h,w=frame.shape[:2]
    cv2.rectangle(frame,(0,h-42),(w-1,h-1),(19,24,33),-1)
    for i,(label, (dx,dy)) in enumerate(VECTORS.items()):
        x=round(w*i/4)+12
        y=h-21
        cv2.arrowedLine(frame,(x,y),(x+8*dx,y+8*dy),COLORS[label],2,cv2.LINE_AA,tipLength=.55)
        font=.48 if w>=420 else .31
        cv2.putText(frame,label,(x+12,y+5),cv2.FONT_HERSHEY_SIMPLEX,font,COLORS[label],1,cv2.LINE_AA)

def flow(prev, cur, mask):
    p=cv2.goodFeaturesToTrack(prev,160,.02,9,mask=mask,blockSize=5)
    if p is None:
        return np.empty((0,2)),np.empty((0,2))
    opts=dict(winSize=(21,21),maxLevel=3)
    q,ok,_=cv2.calcOpticalFlowPyrLK(prev,cur,p,None,**opts)
    if q is None or ok is None:
        return np.empty((0,2)),np.empty((0,2))
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None,**opts)
    if back is None or back_ok is None:
        return np.empty((0,2)),np.empty((0,2))
    p,q,back=(x.reshape(-1,2) for x in (p,q,back))
    h,w=prev.shape
    good=((ok.ravel()==1)&(back_ok.ravel()==1)&np.isfinite(q).all(axis=1)&
          (np.linalg.norm(p-back,axis=1)<=1)&(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h))
    return p[good],q[good]-p[good]

def process(source, output, report, roi, min_motion, max_frames):
    source, output, report=map(lambda x:Path(x).resolve(),(source,output,report))
    if len({source,output,report})!=3 or output.exists() or report.exists():
        raise ValueError("Use distinct paths and new output filenames.")
    if output.suffix.lower()!=".mp4" or report.suffix.lower()!=".csv":
        raise ValueError("Use .mp4 and .csv for the output paths.")
    cap=cv2.VideoCapture(str(source))
    writer=tv=tc=None
    try:
        ok,first=cap.read()
        if not ok:
            raise ValueError("Input is not a decodable video.")
        h,w=first.shape[:2]
        fps=cap.get(cv2.CAP_PROP_FPS)
        if min(h,w)<160 or max(h,w)>1920 or w%2 or h%2 or not math.isfinite(fps) or not 0<fps<=120:
            raise ValueError("Use even sides, 160–1920 pixels, and a valid frame rate.")
        mask=None
        if roi:
            x,y,rw,rh=roi
            if min(x,y)<0 or min(rw,rh)<8 or x+rw>w or y+rh>h:
                raise ValueError("ROI must fit inside the frame.")
            mask=np.zeros((h,w),np.uint8)
            mask[y:y+rh,x:x+rw]=255
        with tempfile.NamedTemporaryFile(dir=output.parent,suffix=".mp4",delete=False) as f: tv=Path(f.name)
        with tempfile.NamedTemporaryFile(dir=report.parent,suffix=".csv",delete=False) as f: tc=Path(f.name)
        writer=cv2.VideoWriter(str(tv),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
        if not writer.isOpened():
            raise ValueError("MP4 encoder did not open.")
        previous=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)
        render_legend(first)
        writer.write(first)
        n=1
        with tc.open("w",newline="") as f:
            csv_out=csv.writer(f)
            csv_out.writerow(("frame","nominal_seconds","status","up","down","right","left","median_dx_px","median_dy_px"))
            while n<max_frames:
                ok,frame=cap.read()
                if not ok: break
                if frame.shape[:2]!=(h,w):
                    raise ValueError("Variable frame sizes are unsupported.")
                current=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                cut=float(np.mean(cv2.absdiff(previous,current)))>=55
                p,d=flow(previous,current,mask) if not cut else (np.empty((0,2)),np.empty((0,2)))
                moving=np.linalg.norm(d,axis=1)>=min_motion
                totals=dict.fromkeys(VECTORS,0)
                if roi:
                    cv2.rectangle(frame,(x,y),(x+rw-1,y+rh-1),(140,161,174),1)
                for point,delta in zip(p[moving],d[moving]):
                    label=direction(*delta)
                    totals[label]+=1
                    a=tuple(np.rint(point).astype(int))
                    v=delta*min(7,32/max(np.linalg.norm(delta),.001))
                    b=tuple(np.rint(point+v).astype(int))
                    cv2.arrowedLine(frame,a,b,(20,21,28),5,cv2.LINE_AA,tipLength=.30)
                    cv2.arrowedLine(frame,a,b,COLORS[label],2,cv2.LINE_AA,tipLength=.30)
                med=np.median(d[moving],axis=0) if moving.any() else ("","")
                status="possible_cut" if cut else ("no_reliable_features" if not len(p) else ("motion" if moving.any() else "below_threshold"))
                csv_out.writerow((n,f"{n/fps:.3f}",status,*totals.values(),*med))
                render_legend(frame)
                writer.write(frame)
                previous=current
                n+=1
        if n<2:
            raise ValueError("Input needs at least two frames.")
        writer.release()
        writer=None
        import os
        os.link(tv,output)
        try: os.link(tc,report)
        except OSError:
            output.unlink()
            raise
    finally:
        cap.release()
        if writer is not None: writer.release()
        for t in (tv,tc):
            if t is not None: t.unlink(missing_ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("overlay")
    parser.add_argument("csv")
    parser.add_argument("--roi",type=int,nargs=4,metavar=("X","Y","W","H"))
    parser.add_argument("--min-motion",type=float,default=.75)
    parser.add_argument("--max-frames",type=int,default=420)
    a=parser.parse_args()
    if not math.isfinite(a.min_motion) or not .1<=a.min_motion<=30 or not 2<=a.max_frames<=1800:
        parser.error("Use 0.1–30 px and 2–1800 frames.")
    try: process(a.input,a.overlay,a.csv,a.roi,a.min_motion,a.max_frames)
    except (ValueError,OSError,cv2.error) as e: parser.exit(2,str(e)+"\n")

if __name__=="__main__":
    main()
