"""Patch pinned HY-World trainer to ignore artificial RGB pixels in losses.

Run inside a disposable checkout/container. Fails closed if the audited source
changes, and is safe to run repeatedly. Depth masks are deliberately separate.
"""
import sys
from pathlib import Path


def replace_once(path, old, new, marker):
    text = path.read_text()
    if marker in text:
        return
    if text.count(old) != 1:
        raise SystemExit(f'{path}: expected exactly one patch location for {marker}')
    path.write_text(text.replace(old, new, 1))


def patch(root):
    world = Path(root) / 'hyworld2' / 'worldgen'
    dataset = world / 'gs' / 'opencv.py'
    trainer = world / 'world_gs_trainer.py'
    replace_once(dataset, '''            T2 = align_principal_axes(points)
''', '''            # STREETWALK_SKY_NORMALIZATION: far sky must not determine
            # the orientation of the street or its up/down heuristic.
            ground_points = points[~sky_mask] if sky_mask is not None and (~sky_mask).sum() >= 3 else points
            T2 = align_principal_axes(ground_points)
''', 'STREETWALK_SKY_NORMALIZATION')
    replace_once(dataset, '''            if np.median(points[:, 2]) > np.mean(points[:, 2]):
''', '''            ground_points = points[~sky_mask] if sky_mask is not None and (~sky_mask).sum() >= 3 else points
            if np.median(ground_points[:, 2]) > np.mean(ground_points[:, 2]):  # STREETWALK_SKY_UP
''', 'STREETWALK_SKY_UP')
    replace_once(dataset, '''        if self.load_depths:
            depth_path = self.parser.depth_dict[camera_id]
''', '''        # STREETWALK_RGB_MASK: artificial/inpainted input pixels have no RGB target.
        rgb_mask_dir = os.path.join(self.parser.data_dir, "rgb_masks")
        if os.path.isdir(rgb_mask_dir):
            rgb_mask_path = os.path.join(rgb_mask_dir, image_name + ".png")
            if not os.path.isfile(rgb_mask_path):
                raise FileNotFoundError(rgb_mask_path)
            rgb_mask = np.array(Image.open(rgb_mask_path).convert("L")) > 127
            if rgb_mask.shape != image.shape[:2]:
                raise ValueError("RGB mask dimensions must match image; data_factor and patch_size must be 1 and None")
            data["rgb_mask"] = torch.from_numpy(rgb_mask.copy()).bool()

        if self.load_depths:
            depth_path = self.parser.depth_dict[camera_id]
''', 'STREETWALK_RGB_MASK')
    replace_once(trainer, '''            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
''', '''            # STREETWALK_RGB_MASK: no gradient through artificial target pixels.
            # Keep rendered values in both images at invalid positions, so SSIM
            # and LPIPS do not learn the fabricated patch or its boundary.
            rgb_mask = data.get("rgb_mask")
            if rgb_mask is not None:
                rgb_mask = rgb_mask.to(device).unsqueeze(-1)
                if not rgb_mask.any():
                    raise ValueError("RGB supervision mask contains no valid pixels")
                rgb_pixels = torch.where(rgb_mask, pixels, colors.detach())
                l1loss = (torch.abs(colors - rgb_pixels) * rgb_mask).sum() / (rgb_mask.sum() * colors.shape[-1])
            else:
                rgb_pixels = pixels
                l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), rgb_pixels.permute(0, 3, 1, 2), padding="valid"
            )
''', 'STREETWALK_RGB_MASK: no gradient')
    replace_once(trainer, '''                pixels_p = torch.clip(pixels.permute(0, 3, 1, 2), 0, 1)  # [1, 3, H, W]
''', '''                pixels_p = torch.clip(rgb_pixels.permute(0, 3, 1, 2), 0, 1)  # STREETWALK_RGB_LPIPS
''', 'STREETWALK_RGB_LPIPS')
    replace_once(trainer, '''            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]
''', '''            # STREETWALK_EVAL_MASK: depth validity is not image validity.
            # Render the whole frame, including sky, for honest previews.
            masks = None
            height, width = pixels.shape[1:3]
''', 'STREETWALK_EVAL_MASK')
    replace_once(trainer, '''                pixels_p = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
''', '''                # STREETWALK_EVAL_RGB: exclude artificial input from metrics.
                rgb_mask = data.get("rgb_mask")
                metric_pixels = (torch.where(rgb_mask.to(device).unsqueeze(-1), pixels, colors)
                                 if rgb_mask is not None else pixels)
                pixels_p = metric_pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
''', 'STREETWALK_EVAL_RGB')
    replace_once(trainer, '''                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
''', '''                # STREETWALK_EVAL_PSNR: normalize over valid pixels only.
                if rgb_mask is not None:
                    valid = rgb_mask.to(device).unsqueeze(-1)
                    if not valid.any():
                        raise ValueError("RGB supervision mask contains no valid pixels")
                    mse = (((colors - pixels) ** 2) * valid).sum() / (valid.sum() * colors.shape[-1])
                    metrics["psnr"].append(-10 * torch.log10(mse.clamp_min(1e-10)))
                else:
                    metrics["psnr"].append(self.psnr(colors_p, pixels_p))
''', 'STREETWALK_EVAL_PSNR')


if __name__ == '__main__':
    patch(sys.argv[1])
