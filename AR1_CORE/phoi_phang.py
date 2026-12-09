"""Rectify a planar workpiece from four user-confirmed corners."""

import numpy as np
from PIL import Image


def plate_candidates(image):
    """Find bright, approximately rectangular workpieces on a darker table."""
    import cv2

    gray=np.asarray(image.convert('L'))
    lit=gray[gray>15]
    if not len(lit):
        return []
    base,_=cv2.threshold(lit,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    area=gray.size
    smooth=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(smooth,22,58)
    masks=[cv2.morphologyEx((gray>threshold).astype(np.uint8),cv2.MORPH_CLOSE,
                            np.ones((width,width),np.uint8))
           for width,threshold in ((7,base+12),(7,base),(7,base-10),
                                   (15,base+12),(15,base),(15,base-10),(15,base+25))]
    masks.append(cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)))
    for mask in masks:
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        candidates=[]
        clipped=[]
        for contour in contours:
            a=cv2.contourArea(contour)
            if not .06*area<=a<=.72*area:
                continue
            x,y,w,h=cv2.boundingRect(contour)
            if x<=1 or y<=1 or x+w>=gray.shape[1]-1 or y+h>=gray.shape[0]-1:
                region=np.zeros_like(gray)
                cv2.drawContours(region,[contour],-1,1,-1)
                clipped.append(float(np.median(gray[region!=0])))
                continue
            hull=cv2.convexHull(contour)
            if a<.85*cv2.contourArea(hull):
                continue
            quad=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
            if len(quad)!=4 or not cv2.isContourConvex(quad) or cv2.contourArea(quad)<.85*a:
                continue
            corners=quad.reshape(4,2).astype(float)
            center=corners.mean(axis=0)
            angle=np.arctan2(corners[:,1]-center[1],corners[:,0]-center[0])
            corners=corners[np.argsort(angle)]
            edges=np.roll(corners,-1,axis=0)-corners
            length=np.linalg.norm(edges,axis=1)
            if length.min()<45 or length.max()>3*length.min():
                continue
            unit=edges/length[:,None]
            if np.max(abs(np.sum(unit*np.roll(unit,-1,axis=0),axis=1)))>.40:
                continue
            candidates.append(corners)
        if candidates:
            if len(candidates)==1 and clipped:
                region=np.zeros_like(gray)
                cv2.fillConvexPoly(region,np.rint(candidates[0]).astype(np.int32),1)
                if max(clipped)>np.median(gray[region!=0])+10:
                    raise AmbiguousWorkpiece('Có vật thể sáng lớn bị cắt ở mép ảnh. Hãy chọn riêng vùng phôi.')
            return candidates
    return []


class AmbiguousWorkpiece(ValueError):
    stage='workpiece_ambiguous'


def rectify(image, corners, size=(504, 600)):
    source = np.asarray(corners, dtype=float)
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError('Cần đúng bốn góc phôi.')
    edges = np.roll(source, -1, axis=0) - source
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0]*next_edges[:, 1] - edges[:, 1]*next_edges[:, 0]
    if np.any(turns <= 0) or np.min(np.linalg.norm(edges,axis=1))<10:
        raise ValueError('Chọn đúng thứ tự: trên trái, trên phải, dưới phải, dưới trái.')
    w,h = size
    target = [(0,0),(w-1,0),(w-1,h-1),(0,h-1)]
    matrix, values = [], []
    for (x,y),(u,v) in zip(target,source):
        matrix.extend(([x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]))
        values.extend((u,v))
    try:
        coefficients = np.linalg.solve(matrix,values)
    except np.linalg.LinAlgError as error:
        raise ValueError('Không xác định được phép chỉnh phối cảnh.') from error
    return image.transform(size,Image.Transform.PERSPECTIVE,coefficients,
                           resample=Image.Resampling.BICUBIC)
