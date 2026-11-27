"""Build an eight-panorama viewer from exported normalized camera metadata."""
import argparse
import json
from pathlib import Path

from add_sharpen_preview import add_toggle
from make_pano_viewer_metadata import make_metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','cameras','prior','template'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--stride',type=int,default=24)
    a=p.parse_args();out=Path(a.out)
    metadata=make_metadata(a.cameras,a.prior,a.stride)
    if len(metadata['cameras'])!=8:raise ValueError('Expected eight cameras')
    (out/'scene.json').write_text(json.dumps(metadata,indent=2)+'\n')
    html=Path(a.template).read_text()
    html=html.replace('Experimental TSDF-guided splats','Garden of the Gods — shared-depth experiment')
    html=html.replace('Green dots mark the four capture locations, roughly 30 m end to end. Scale is estimated from GPS.','Camera positions are estimated from Street View metadata. <label><input id="markers" type="checkbox"> Show camera markers</label>')
    html=html.replace('<button id="overview">Overview</button><button id="p0">Camera 1</button><button id="p1">Camera 2</button><button id="p2">Camera 3</button><button id="p3">Camera 4</button>', '<button id="overview">Overview</button><div id="camera-buttons"></div>')
    html=html.replace("data.cameras.forEach((_,i)=>document.querySelector('#p'+i).onclick=()=>capture(i));", "data.cameras.forEach((_,i)=>{const b=document.createElement('button');b.textContent='Camera '+(i+1);b.onclick=()=>capture(i);document.querySelector('#camera-buttons').appendChild(b)});")
    html=html.replace(');overview();',');capture(3);')
    old="scene.add(mesh);scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0x21ff86})));for(const p of pts){let marker=new THREE.Mesh(new THREE.SphereGeometry(.22,12,8),new THREE.MeshBasicMaterial({color:0x21ff86}));marker.position.copy(p);scene.add(marker)}"
    new="scene.add(mesh);const markers=new THREE.Group();markers.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0x21ff86})));for(const p of pts){let marker=new THREE.Mesh(new THREE.SphereGeometry(.12,12,8),new THREE.MeshBasicMaterial({color:0x21ff86}));marker.position.copy(p);markers.add(marker)}markers.visible=false;scene.add(markers);document.querySelector('#markers').onchange=e=>markers.visible=e.target.checked"
    if old not in html:raise ValueError('Unsupported marker layout')
    html=html.replace(old,new)
    html=html.replace('Loaded · 4 panoramas, 144 views','Loaded · 8 panoramas, 192 views')
    if 'id="camera-buttons"' not in html:raise ValueError('Unsupported viewer template')
    html=add_toggle(html).replace('id="sharpen" type="checkbox"','id="sharpen" type="checkbox" checked')
    (out/'index.html').write_text(html)


if __name__=='__main__':main()
