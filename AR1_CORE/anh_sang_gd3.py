"""Chiếu sáng/vật liệu trong MJCF. Không mô phỏng quang phổ hoặc nhiệt hồ quang."""
from xml.etree import ElementTree as ET
LIGHTS=('deu','lech','phan-xa')

def configure_lighting(xml,mode):
    if mode not in LIGHTS: raise ValueError('Unknown light profile')
    world=xml.find('worldbody'); light=world.find("light[@name='workshop_light']")
    steel=xml.find("asset/material[@name='steel']")
    if light is None or steel is None: raise ValueError('Thiếu workshop_light/steel của GD2')
    settings={
        'deu':('0 0 1','0 0 -1','.55 .55 .55','.45 .45 .45','.18','.35'),
        'lech':('0 -.35 .50','0 .65 -1','.76 .70 .62','.10 .10 .10','.25','.35'),
        'phan-xa':('.18 -.23 .55','-.25 .45 -1','.85 .85 .85','.20 .20 .20','.85','.85')}
    pos,direction,diffuse,ambient,spec,shine=settings[mode]
    for k,v in dict(pos=pos,dir=direction,diffuse=diffuse,ambient=ambient,castshadow='true' if mode=='lech' else 'false').items(): light.set(k,v)
    steel.set('specular',spec); steel.set('shininess',shine)
    ET.SubElement(world,'light',name='gd3_fill',pos='0 .45 .75',dir='0 -.5 -1',diffuse='.18 .18 .20',specular='.05 .05 .05',castshadow='false')
    return xml
