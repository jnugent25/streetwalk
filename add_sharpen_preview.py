"""Add an optional screen-space sharpening toggle to a local scene viewer."""
import argparse
from pathlib import Path

EXTRA_IMPORTS = """import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {ShaderPass} from 'three/addons/postprocessing/ShaderPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
"""
SHARPEN_SETUP = """
 const composer=new EffectComposer(renderer);composer.addPass(new RenderPass(scene,camera));
 const sharpen=new ShaderPass({uniforms:{tDiffuse:{value:null},resolution:{value:new THREE.Vector2(1,1)}},
 vertexShader:`varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
 fragmentShader:`uniform sampler2D tDiffuse;uniform vec2 resolution;varying vec2 vUv;
 void main(){vec2 d=1.0/resolution;vec4 c=texture2D(tDiffuse,vUv);
 vec3 avg=(texture2D(tDiffuse,vUv+vec2(d.x,0.)).rgb+texture2D(tDiffuse,vUv-vec2(d.x,0.)).rgb+
 texture2D(tDiffuse,vUv+vec2(0.,d.y)).rgb+texture2D(tDiffuse,vUv-vec2(0.,d.y)).rgb)*.25;
 gl_FragColor=vec4(clamp(c.rgb+0.30*(c.rgb-avg),0.,1.),c.a);}`});composer.addPass(sharpen);composer.addPass(new OutputPass());
 function resizeSharpen(){composer.setPixelRatio(renderer.getPixelRatio());composer.setSize(innerWidth,innerHeight);renderer.getDrawingBufferSize(sharpen.uniforms.resolution.value)}
 resizeSharpen();const useSharpen=document.querySelector('#sharpen');
"""


def add_toggle(html):
    if 'id="sharpen"' in html:
        raise ValueError('Viewer already has the sharpening toggle')
    marker="const state=document.querySelector('#state');"
    camera=" const pts=data.cameras.map"
    render="renderer.setSize(innerWidth,innerHeight)});renderer.setAnimationLoop(()=>{controls.update();renderer.render(scene,camera)});"
    if html.count(marker)!=1 or html.count(camera)!=1 or html.count(render)!=1:
        raise ValueError('Unsupported viewer structure')
    html=html.replace('<button id="overview">','<div><label><input id="sharpen" type="checkbox"> Screen-space sharpening</label></div><button id="overview">',1)
    html=html.replace(marker,EXTRA_IMPORTS+marker,1)
    html=html.replace(camera,SHARPEN_SETUP+camera,1)
    html=html.replace(render,"renderer.setSize(innerWidth,innerHeight);resizeSharpen()});renderer.setAnimationLoop(()=>{controls.update();if(useSharpen.checked)composer.render();else renderer.render(scene,camera)});",1)
    return html


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('viewer');a=p.parse_args()
    path=Path(a.viewer);path.write_text(add_toggle(path.read_text()))


if __name__=='__main__':main()
