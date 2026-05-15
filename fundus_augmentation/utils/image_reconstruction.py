import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation, distance_transform_edt
from typing import Optional
from tqdm import tqdm
import math 


class FundusReconstructor:
    """
    Reconstructs a colour fundus image by:

      Step 1 — Inpaint old vessels
      Step 2 — Colour new vessels using a global vessel RGB mean and a fitted
               grayscale shadow profile

    Parameters
    ----------
    rgb_image          : (3, H, W) RGB image of the fundus
    old_vessel_mask     : any shape ending in (H, W), vessels = 1
    new_vessel_mask     : any shape ending in (H, W), vessels = 1
    object_mask         : any shape ending in (H, W), region to keep = 1
    distance_transform  : optional, any shape ending in (H, W)
    skeleton            : optional, any shape ending in (H, W)
    inpaint_sigma       : Gaussian sigma for background interpolation
    inpaint_iterations  : number of inpainting passes
    """

    def __init__(self, 
            rgb_image, 
            old_vessels, 
            new_vessels, 
            object_mask, 
            distance_transform=None, 
            skeleton=None, 
            inpaint_sigma=5.0, 
            inpaint_iterations=3,
            soft_mask_sigma=3.0
            
            ):
        # Hyperparameters for inpainting old vessels
        self.soft_mask_sigma = soft_mask_sigma
        self.inpaint_sigma = inpaint_sigma
        self.inpaint_iterations = inpaint_iterations
        self.rgb = rgb_image.astype(np.float32)
        if self.rgb.max() > 1.0:
            self.rgb /= 255.0

        self.object_mask = object_mask.astype(bool)
        self.distance_transform = distance_transform.astype(np.float32) if distance_transform is not None else None
        self.skeleton = skeleton.astype(bool) if skeleton is not None else None

        self.old_vessels = self.dict_to_vessels(old_vessels)
        self.new_vessels = self.dict_to_vessels(new_vessels)
    
    def dict_to_vessels(self, vessels_dict):
        if isinstance(vessels_dict, list):
            return vessels_dict
        else:
            return list(vessels_dict.values())
    

    def sample_rgb(self, x, y):
        H, W, _ = self.rgb.shape

        x = np.clip(x, 0, W - 1)
        y = np.clip(y, 0, H - 1)

        x0 = int(np.floor(x))
        y0 = int(np.floor(y))
        x1 = min(x0 + 1, W - 1)
        y1 = min(y0 + 1, H - 1)

        dx = x - x0
        dy = y - y0

        p00 = self.rgb[y0, x0]
        p10 = self.rgb[y0, x1]
        p01 = self.rgb[y1, x0]
        p11 = self.rgb[y1, x1]

        return (
            (1 - dx) * (1 - dy) * p00 +
            dx * (1 - dy) * p10 +
            (1 - dx) * dy * p01 +
            dx * dy * p11
        )

    def extract_vessel_profiles(self, vessel):
        coords = np.asarray(vessel["coords"], dtype=float)
        widths = np.asarray(vessel["width"], dtype=float) / 2.0
        if widths.ndim == 0:
            widths = np.full(len(coords), float(widths))

        profiles = []

        for i, (x, y) in enumerate(coords):
            r = max(1.0, float(widths[i]))

            if len(coords) == 1:
                t = np.array([1.0, 0.0], dtype=float)
            elif i == 0:
                t = coords[1] - coords[0]
            elif i == len(coords) - 1:
                t = coords[-1] - coords[-2]
            else:
                t = coords[i + 1] - coords[i - 1]

            nrm = np.linalg.norm(t)
            if nrm == 0:
                t = np.array([1.0, 0.0], dtype=float)
            else:
                t = t / nrm

            normal = np.array([-t[1], t[0]], dtype=float)

            n = max(1, int(2 * math.ceil(r)) + 1)
            u = np.linspace(-1.0, 1.0, n)

            rgb = np.array([
                self.sample_rgb(x + uu * r * normal[0], y + uu * r * normal[1])
                for uu in u
            ], dtype=np.float32)

            profiles.append({"u": u, "rgb": rgb})

        return coords, widths, profiles

    def map_to_new_vessels(self, old_profiles, old_vessel, new_vessel):
        old_coords = np.asarray(old_vessel["coords"], dtype=float)
        new_coords = np.asarray(new_vessel["coords"], dtype=float)

        old_widths = np.asarray(old_vessel["width"], dtype=float) / 2.0
        new_widths = np.asarray(new_vessel["width"], dtype=float) / 2.0

        if old_widths.ndim == 0:
            old_widths = np.full(len(old_coords), float(old_widths))
        if new_widths.ndim == 0:
            new_widths = np.full(len(new_coords), float(new_widths))

        s_old = normalized_arclength(old_coords)
        s_new = normalized_arclength(new_coords)

        mapped = []

        for sn, r_new in zip(s_new, new_widths):
            j1 = np.searchsorted(s_old, sn)
            j0 = max(j1 - 1, 0)
            j1 = min(j1, len(s_old) - 1)

            if s_old[j0] == s_old[j1]:
                a = 0.0
            else:
                a = (sn - s_old[j0]) / (s_old[j1] - s_old[j0])

            n = max(1, int(2 * math.ceil(r_new)) + 1)
            u_new = np.linspace(-1.0, 1.0, n)

            c0 = interp_rgb_1d(old_profiles[j0]["u"], old_profiles[j0]["rgb"], u_new)
            c1 = interp_rgb_1d(old_profiles[j1]["u"], old_profiles[j1]["rgb"], u_new)

            c = (1.0 - a) * c0 + a * c1
            mapped.append(c.tolist())

        return mapped

    def reconstruct_vessel(self, coords, widths, mask_shape):
        H, W = mask_shape
        out = np.zeros((H, W), dtype=bool)

        for (x, y), r in zip(coords, widths):
            x = int(round(x))
            y = int(round(y))
            r = int(math.ceil(r))

            y0, y1 = max(0, y - r), min(H, y + r + 1)
            x0, x1 = max(0, x - r), min(W, x + r + 1)

            yy, xx = np.ogrid[y0:y1, x0:x1]
            local_mask = (yy - y) ** 2 + (xx - x) ** 2 <= r ** 2

            out[y0:y1, x0:x1] |= local_mask

        return out

    def reconstruct_mask(self, mask_shape):
        vessel_mask = np.zeros(mask_shape, dtype=bool)      # new vessels
        old_vessel_mask = np.zeros(mask_shape, dtype=bool)  # old vessels
        mapped_vessels = []

        for old_vessel, new_vessel in zip(self.old_vessels, self.new_vessels):
            # colour mapping
            _, _, old_profiles = self.extract_vessel_profiles(old_vessel)
            mapped = self.map_to_new_vessels(old_profiles, old_vessel, new_vessel)
            mapped_vessels.append(mapped)

            # --- new vessel mask ---
            new_coords = new_vessel["coords"]
            new_widths = np.asarray(new_vessel["width"], dtype=float) / 2.0
            if new_widths.ndim == 0:
                new_widths = np.full(len(new_coords), float(new_widths))

            vessel_mask |= self.reconstruct_vessel(new_coords, new_widths, mask_shape)

            # --- old vessel mask ---
            old_coords = old_vessel["coords"]
            old_widths = np.asarray(old_vessel["width"], dtype=float) / 2.0
            if old_widths.ndim == 0:
                old_widths = np.full(len(old_coords), float(old_widths))

            old_vessel_mask |= self.reconstruct_vessel(old_coords, old_widths, mask_shape)

        return vessel_mask, old_vessel_mask, mapped_vessels

    def paint_vessels(self, mapped_vessels):
        H, W, _ = self.rgb.shape
        out = np.zeros((H, W, 3), dtype=np.float32)
        weight = np.zeros((H, W), dtype=np.float32)

        for vessel_data, vessel in zip(mapped_vessels, self.new_vessels):
            coords = np.asarray(vessel["coords"], dtype=float)
            widths = np.asarray(vessel["width"], dtype=float) / 2.0

            if widths.ndim == 0:
                widths = np.full(len(coords), float(widths))

            for i, ((x, y), r, colors) in enumerate(zip(coords, widths, vessel_data)):
                if len(colors) == 0:
                    continue

                if len(coords) == 1:
                    t = np.array([1.0, 0.0])
                elif i == 0:
                    t = coords[1] - coords[0]
                elif i == len(coords) - 1:
                    t = coords[-1] - coords[-2]
                else:
                    t = coords[i + 1] - coords[i - 1]

                t = t / (np.linalg.norm(t) + 1e-8)
                n = np.array([-t[1], t[0]])

                colors = np.asarray(colors)
                K = len(colors)
                u = np.linspace(-1.0, 1.0, K)

                for uu, col in zip(u, colors):
                    px = int(round(x + uu * r * n[0]))
                    py = int(round(y + uu * r * n[1]))

                    rr = max(1, int(round(r * 0.5)))
                    y0, y1 = max(0, py - rr), min(H, py + rr + 1)
                    x0, x1 = max(0, px - rr), min(W, px + rr + 1)

                    yy, xx = np.ogrid[y0:y1, x0:x1]
                    disk = (yy - py) ** 2 + (xx - px) ** 2 <= rr ** 2

                    patch = out[y0:y1, x0:x1]
                    wpatch = weight[y0:y1, x0:x1]
                    patch[disk] += col
                    wpatch[disk] += 1.0
                    out[y0:y1, x0:x1] = patch
                    weight[y0:y1, x0:x1] = wpatch

        paint_mask = weight > 0
        out[paint_mask] /= weight[paint_mask, None]
        return out, paint_mask


    def reconstruct(self):
        shape = self.rgb.shape[:-1]
        vessel_mask, old_vessel_mask, mapped_vessels = self.reconstruct_mask(shape)

        background = self._inpaint_old_vessels(old_vessel_mask)
        result = background.copy()

        painted_vessels, paint_mask = self.paint_vessels(mapped_vessels)

        final_mask = vessel_mask & paint_mask
        result[final_mask] = painted_vessels[final_mask]

        result *= self.object_mask[:, :, None]
        return result

    def _inpaint_old_vessels(self,old_mask) -> np.ndarray:
        img_np = self.rgb
        mask_np = binary_dilation(old_mask, iterations=2)
        weight = (~mask_np).astype(np.float32)

        result = img_np.copy()
        for _ in range(self.inpaint_iterations):
            result_masked = result * weight[..., None]
            blurred_vals = gaussian_filter(result_masked, sigma=(self.inpaint_sigma, self.inpaint_sigma, 0))
            blurred_wt = gaussian_filter(weight, sigma=self.inpaint_sigma)

            denom = np.maximum(blurred_wt, 1e-8)[..., None]
            filled = blurred_vals / denom
            result[mask_np] = filled[mask_np]

        return result.astype(np.float32)
    

def normalized_arclength(coords):
    pts = np.asarray(coords, dtype=float)
    if len(pts) == 1:
        return np.array([0.0])
    d = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1))
    s = np.r_[0.0, np.cumsum(d)]
    return s / s[-1] if s[-1] > 0 else s

def interp_rgb_1d(u_src, rgb_src, u_tgt):
    # rgb_src: shape (N, 3)
    out = np.stack(
        [np.interp(u_tgt, u_src, rgb_src[:, c]) for c in range(3)],
        axis=-1
    )
    return out

# ── Convenience wrapper ───────────────────────────────────────────────────────

def reconstruct_fundus(
    rgb_image: np.ndarray,
    old_vessels: np.ndarray,
    new_vessels: np.ndarray,
    object_mask: np.ndarray,
    distance_transform: Optional[np.ndarray] = None,
    skeleton: Optional[np.ndarray] = None,
    inpaint_sigma: float = 10.0,
    inpaint_iterations: int = 4,
    soft_mask_sigma: float = 3.0
) -> np.ndarray:
    return FundusReconstructor(
        rgb_image=rgb_image,
        old_vessels=old_vessels,
        new_vessels=new_vessels,
        object_mask=object_mask,
        distance_transform=distance_transform,
        skeleton=skeleton,
        soft_mask_sigma=soft_mask_sigma,
        inpaint_sigma=inpaint_sigma,
        inpaint_iterations=inpaint_iterations,
    ).reconstruct()

