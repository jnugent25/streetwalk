"""Experimental Open3D TSDF fusion of consolidated panorama depth maps.

Requires Open3D and OpenCV. Input depth and camera poses must share units.
This integrates panorama-derived perspective views into one metric volume.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def project_sphere(sphere, source_pose, target_pose, k, size):
    h, w = sphere.shape
    yy, xx = np.indices((size, size), dtype=np.float32)
    rays = np.stack(((xx-k[0, 2])/k[0, 0], (yy-k[1, 2])/k[1, 1], np.ones_like(xx)), axis=-1)
    # Transform target rays to the sphere's reference crop frame.
    directions = rays @ target_pose[:3, :3].T @ source_pose[:3, :3]
    longitude = np.arctan2(directions[..., 0], directions[..., 2])
    latitude = np.arctan2(directions[..., 1], np.hypot(directions[..., 0], directions[..., 2]))
    u = ((longitude/(2*np.pi)+.5)*w-.5).astype(np.float32)
    v = ((latitude/np.pi+.5)*h-.5).astype(np.float32)
    radial = cv2.remap(sphere, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    return radial / np.linalg.norm(rays, axis=-1)


def main():
    import open3d as o3d
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('depth','spheres','images','out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--scale', type=float, required=True)
    p.add_argument('--voxel-m', type=float, default=.1)
    p.add_argument('--truncation-m', type=float, default=.3)
    p.add_argument('--max-depth-m', type=float, default=45)
    p.add_argument('--size', type=int, default=378)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    src = Path(a.depth)
    poses = np.load(src/'poses.npy', mmap_mode='r')[0]
    intr = np.load(src/'intrinsics.npy', mmap_mode='r')[0]
    mask = np.load(src/'valid_mask.npy', mmap_mode='r')[0]
    images = sorted(Path(a.images).glob('*.png'))
    spheres = sorted(Path(a.spheres).glob('pano_*.npz'))
    if len(images) != len(poses) or len(images) != 36*len(spheres): raise ValueError('Expected 36 crop views per panorama')
    volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel_m, sdf_trunc=a.truncation_m, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for group, path in enumerate(spheres):
        data = np.load(path); sphere = data['median']
        for offset in range(0, 36, 2):
            i = group*36+offset
            k = intr[i].copy(); factor = a.size/mask.shape[1]; k[:2] *= factor
            depth = project_sphere(sphere, poses[group*36], poses[i], k, a.size)*a.scale
            valid = cv2.resize(mask[i].astype(np.uint8), (a.size,a.size), interpolation=cv2.INTER_NEAREST) > 0
            depth[~valid | ~np.isfinite(depth) | (depth > a.max_depth_m)] = 0
            image = cv2.imread(str(images[i]), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(cv2.resize(image, (a.size,a.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(image)), o3d.geometry.Image(np.ascontiguousarray(depth.astype(np.float32))), depth_scale=1., depth_trunc=a.max_depth_m, convert_rgb_to_intensity=False)
            camera = o3d.camera.PinholeCameraIntrinsic(a.size,a.size,float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2]))
            pose = poses[i].astype(np.float64).copy(); pose[:3, 3] *= a.scale
            volume.integrate(rgbd, camera, np.linalg.inv(pose))
        print(f'Integrated panorama {group+1}/{len(spheres)}', flush=True)
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out/'surface.ply'), mesh)
    points = volume.extract_point_cloud()
    o3d.io.write_point_cloud(str(out/'surface-points.ply'), points)
    (out/'report.json').write_text(json.dumps({'method':'Open3D scalable TSDF', 'voxel_m':a.voxel_m, 'truncation_m':a.truncation_m, 'max_depth_m':a.max_depth_m, 'vertices':len(mesh.vertices), 'triangles':len(mesh.triangles), 'points':len(points.points), 'note':'Predicted depths; not independent ground truth.'}, indent=2)+'\n')
    print(f'TSDF: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, {len(points.points)} surface points', flush=True)


if __name__ == '__main__':
    main()
