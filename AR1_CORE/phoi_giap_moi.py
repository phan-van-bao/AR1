"""Two distinct butt-joint workpieces; closed meshes without internal triangle walls."""
from xml.etree import ElementTree as ET
import numpy as np
from shapely.geometry import LineString,Polygon,Point,box
from shapely import constrained_delaunay_triangles
from shapely.geometry.polygon import orient
BOUNDS=(-.125,-.105,.125,.105)  # Combined workpiece envelope: 250 x 210 mm.
Z_BOTTOM,Z_TOP=.12,.13

def joint_parts(points,gap_mm=2,bounds=BOUNDS):
    pts=np.asarray(points,float)
    if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<2 or not np.isfinite(pts).all():raise ValueError('Invalid open joint path')
    outline=box(*bounds);line=LineString(pts).simplify(.00015)
    if not line.is_simple:raise ValueError('Rãnh tự cắt; chưa thể ghép thành hai phôi.')
    clipped=line.intersection(outline)
    if clipped.geom_type!='LineString' or clipped.length<.03:raise ValueError('Rãnh phải liên tục trên phôi, dài ít nhất 30 mm.')
    pts=np.asarray(clipped.coords)
    def extensions(start):
        p=pts[0] if start else pts[-1];near=pts[min(5,len(pts)-1)] if start else pts[-min(6,len(pts))];v=p-near;v/=max(np.linalg.norm(v),1e-12)
        if outline.boundary.distance(Point(p))<1e-7:return [p+v*.002]
        result=[]
        for angle in [0,15,-15,30,-30,45,-45,90,-90,180]:
            t=np.deg2rad(angle);d=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@v
            hit=outline.boundary.intersection(LineString([p,p+d]))
            candidates=list(hit.geoms) if hasattr(hit,'geoms') else [hit]
            candidates=[h for h in candidates if h.geom_type=='Point']
            if candidates:
                q=min(candidates,key=lambda h:np.linalg.norm(np.asarray(h.coords[0])-p));result.append(np.asarray(q.coords[0])+d*.002)
        return result
    if not 0<gap_mm<=6:raise ValueError('Khe giáp mối cần trong khoảng (0,6] mm.')
    for a in extensions(True):
        for b in extensions(False):
            extended=LineString([a,*pts,b])
            if not extended.is_simple:continue
            cut=outline.difference(extended.buffer(gap_mm/2000,cap_style=2,join_style=1,quad_segs=2))
            pieces=list(cut.geoms) if cut.geom_type=='MultiPolygon' else [cut]
            if len(pieces)==2 and all(p.geom_type=='Polygon' and p.area>1e-5 and not p.interiors for p in pieces):
                return sorted(pieces,key=lambda p:(p.centroid.y,p.centroid.x)),extended.intersection(outline)
    raise ValueError('Không tách được đúng hai phôi. Đường hở cần nối được ra hai mép phôi mà không tự cắt.')

def extrude(poly):
    poly=orient(poly,sign=1.0);xy=[];lookup={}
    def vertex(p):
        key=tuple(round(float(a),10) for a in p)
        if key not in lookup:lookup[key]=len(xy);xy.append(key)
        return lookup[key]
    triangles=[]
    for tri in constrained_delaunay_triangles(poly).geoms:
        p=np.asarray(tri.exterior.coords)[:3]
        if (p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[1,1]-p[0,1])*(p[2,0]-p[0,0])<0:p=p[::-1]
        triangles.append(tuple(vertex(q) for q in p))
    ring=[vertex(p) for p in list(poly.exterior.coords)[:-1]];n=len(xy)
    vertices=[(x,y,z) for z in [Z_BOTTOM,Z_TOP] for x,y in xy];faces=[]
    for a,b,c in triangles:faces.extend([(c,b,a),(a+n,b+n,c+n)])
    for a,b in zip(ring,ring[1:]+ring[:1]):faces.extend([(a,b,b+n),(a,b+n,a+n)])
    return vertices,faces

def add_joint(xml,points,gap_mm=2,presentation=False):
    world,assets=xml.find('worldbody'),xml.find('asset')
    for name in ['plate_left','plate_right']:
        node=world.find(f"geom[@name='{name}']")
        if node is not None:world.remove(node)
    pieces,joint=joint_parts(points,gap_mm)
    colors=['.34 .43 .52 1','.63 .68 .72 1'] if presentation else ['.49 .54 .59 1','.56 .60 .65 1']
    for name,poly,color in zip(['left','right'],pieces,colors):
        vertices,faces=extrude(poly)
        ET.SubElement(assets,'mesh',name='sheet_'+name,vertex=' '.join(f'{v:.9f}' for p in vertices for v in p),face=' '.join(str(v) for f in faces for v in f))
        ET.SubElement(world,'geom',name='plate_'+name,type='mesh',mesh='sheet_'+name,material='steel',rgba=color,contype='0',conaffinity='0')
    # Clamps grip the combined blank's short edges; pads sit on the workpiece.
    for key,sx,sy in [('00',-1,-1),('01',-1,1),('10',1,-1),('11',1,1)]:
        for prefix,x,z in [('clamp',.15,.137),('clamp_bolt',.15,.150),('clamp_pad',.12,.134)]:
            node=world.find(f"geom[@name='{prefix}{key}']")
            if node is not None:node.set('pos',f'{sx*x} {sy*.082} {z}')
    return pieces,joint
