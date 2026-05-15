import numpy as np
import numba as nb
from numba.typed import List
from dataclasses import dataclass
from collections import defaultdict
import time
import warnings
from .tortuosity_utils import detect_vessel_border, order_vessel_points

@dataclass
class PerturbationParams:
    w: np.ndarray
    omega: np.ndarray
    phi: np.ndarray


@nb.njit(cache=True, fastmath=True)
def _Li_numba(x, y):
    total = 0.0
    for i in range(x.shape[0] - 1):
        dx = x[i + 1] - x[i]
        dy = y[i + 1] - y[i]
        total += (dx * dx + dy * dy) ** 0.5
    return total


@nb.njit(cache=True, fastmath=True)
def _Di_numba(x, y):
    dx = x[-1] - x[0]
    dy = y[-1] - y[0]
    return (dx * dx + dy * dy) ** 0.5


@nb.njit(cache=True, fastmath=True)
def _tortuosity_numba(Tlist, Llist):
    total_L = 0.0
    total_T = 0.0

    for k in range(len(Tlist)):
        li = Llist[k]
        ti = Tlist[k]
        total_L += li
        total_T += ti * li

    if total_L == 0.0:
        return 0.0
    return total_T / total_L


@nb.njit(cache=True, fastmath=True)
def _calibre_numba(calibre_list, length_list):
    total_length = 0.0
    total_calibre = 0.0

    for k in range(len(calibre_list)):
        ci = calibre_list[k]
        li = length_list[k]
        total_length += li
        total_calibre += ci * li

    if total_length == 0.0:
        return 0.0
    return total_calibre / total_length

@nb.njit(cache=True, fastmath=True)
def _arc_param_numba(vessel):
    n = vessel.shape[0]
    s = np.empty(n, dtype=np.float64)
    s[0] = 0.0

    for i in range(1, n):
        dx = vessel[i, 0] - vessel[i - 1, 0]
        dy = vessel[i, 1] - vessel[i - 1, 1]
        s[i] = s[i - 1] + (dx * dx + dy * dy) ** 0.5

    total = s[n - 1]
    if total > 0.0:
        for i in range(n):
            s[i] /= total
    return s


@nb.njit(cache=True, fastmath=True)
def _normal_numba(vessel):
    n = vessel.shape[0]
    normal = np.empty((n, 2), dtype=np.float64)

    for i in range(n):
        if i == 0:
            dx = vessel[1, 0] - vessel[0, 0]
            dy = vessel[1, 1] - vessel[0, 1]
        elif i == n - 1:
            dx = vessel[n - 1, 0] - vessel[n - 2, 0]
            dy = vessel[n - 1, 1] - vessel[n - 2, 1]
        else:
            dx = 0.5 * (vessel[i + 1, 0] - vessel[i - 1, 0])
            dy = 0.5 * (vessel[i + 1, 1] - vessel[i - 1, 1])

        norm = (dx * dx + dy * dy) ** 0.5
        if norm == 0.0:
            normal[i, 0] = 0.0
            normal[i, 1] = 0.0
        else:
            tx = dx / norm
            ty = dy / norm
            normal[i, 0] = -ty
            normal[i, 1] = tx

    return normal


@nb.njit(cache=True, fastmath=True)
def _perturb_vessel_cached(vessel, s, normal, A, w, omega, phi):
    out = np.empty_like(vessel)
    for i in range(vessel.shape[0]):
        disp = (A * w) * np.sin(omega * s[i] + phi)
        out[i, 0] = vessel[i, 0] + disp * normal[i, 0]
        out[i, 1] = vessel[i, 1] + disp * normal[i, 1]
    return out


@nb.njit(cache=True, fastmath=True)
def _tortuosity_at_A(vessels, s_list, normal_list, w, omega, phi, A):
    total_L = 0.0
    total_T = 0.0

    for i in range(len(vessels)):
        out = _perturb_vessel_cached(vessels[i], s_list[i], normal_list[i], A, w[i], omega[i], phi[i])

        x = out[:, 0]
        y = out[:, 1]
        li = _Li_numba(x, y)
        if li == 0.0:
            continue

        di = _Di_numba(x, y)
        if di == 0.0:
            continue

        total_L += li
        total_T += (li / di) * li

    if total_L == 0.0:
        return 0.0
    return total_T / total_L


@nb.njit(cache=True, fastmath=True)
def _straighten_vessel(vessel, alpha):
    out = np.empty_like(vessel)
    p0x, p0y = vessel[0, 0], vessel[0, 1]
    p1x, p1y = vessel[-1, 0], vessel[-1, 1]
    n = vessel.shape[0]

    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        cx = (1.0 - t) * p0x + t * p1x
        cy = (1.0 - t) * p0y + t * p1y
        out[i, 0] = (1.0 - alpha) * vessel[i, 0] + alpha * cx
        out[i, 1] = (1.0 - alpha) * vessel[i, 1] + alpha * cy
    return out



class TortuositySolver:
    def __init__(
        self,
        retina,
        drop_terminal_vessels=False,
        n_drop=0,
        min_length=10,
        drop_probability=1.0,
        rng=None
    ):
        self.retina = retina

        self.drop_terminal_vessels = drop_terminal_vessels
        self.n_drop = n_drop
        self.min_length = min_length
        self.drop_probability = drop_probability

        self.rng = (
            np.random.default_rng()
            if rng is None
            else rng
        )

        self.vessels, self.bifurcation_points, self.endpoint_points = (
            self.generate_vessels()
        )

        self.perturbation_params = self._build_perturbation_params(
            seed=42,
            random_phase=False,
            k=2
        )

    def _is_terminal_vessel(
        self,
        vessel_x,
        vessel_y,
        bif_set,
        end_set
    ):
        n_endpoints = 0
        n_bif_touches = 0

        for x, y in zip(vessel_x, vessel_y):

            pt = (x, y)

            if pt in bif_set:
                n_bif_touches += 1

            if pt in end_set:
                n_endpoints += 1

        return (
            n_endpoints == 1 and
            n_bif_touches <= 1
        )

    def generate_vessels(self):
        skeleton = self.retina.skeleton
        dt = self.retina.distance_transform

        vessels, bifurcation_points, endpoints = detect_vessel_border(
            skeleton,
            ignored_pixels=1,
            return_bifurcation_and_endpoints=True
        )

        bif_set = set(map(tuple, bifurcation_points))
        end_set = set(map(tuple, endpoints))

        ordered_raw = []
        terminal_candidates = []

        # preprocess/order vessels
        for i, vessel in enumerate(vessels):

            vessel_y, vessel_x = order_vessel_points(vessel)

            if len(vessel_x) < self.min_length:
                continue

            ordered_raw.append((i, vessel_x, vessel_y))

            if self._is_terminal_vessel(
                vessel_x,
                vessel_y,
                bif_set,
                end_set
            ):
                terminal_candidates.append(i)

        # choose vessels to drop
        drop_set = set()

        if self.drop_terminal_vessels and len(terminal_candidates) > 0:

            self.rng.shuffle(terminal_candidates)

            for idx in terminal_candidates:

                if len(drop_set) >= self.n_drop:
                    break

                if self.rng.random() <= self.drop_probability:
                    drop_set.add(idx)

        ordered_vessels = {}

        new_idx = 0

        for original_idx, vessel_x, vessel_y in ordered_raw:

            if original_idx in drop_set:
                continue

            coords = np.column_stack(
                (vessel_x, vessel_y)
            ).astype(np.float64)

            length = _Li_numba(
                coords[:, 0],
                coords[:, 1]
            )

            chord = _Di_numba(
                coords[:, 0],
                coords[:, 1]
            )

            xx = np.rint(coords[:, 0]).astype(int)
            yy = np.rint(coords[:, 1]).astype(int)

            w2 = dt[yy, xx]

            tortuosity = (
                length / chord
                if chord > 0.0
                else 0.0
            )

            calibre = 2.0 * w2.mean()

            ordered_vessels[new_idx] = {
                'start_node': (vessel_y[0], vessel_x[0]),
                'end_node': (vessel_y[-1], vessel_x[-1]),
                'coords': coords,
                'length': length,
                'width': 2.0 * w2,
                'chord': chord,
                'tortuosity': tortuosity,
                'calibre': calibre,
            }

            new_idx += 1

        return (
            ordered_vessels,
            bifurcation_points,
            endpoints
        )

    def _build_perturbation_params(self, seed=None, random_phase=False, k=2):
        n = len(self.vessels)
        lengths = np.array([v['length'] for v in self.vessels.values()], dtype=float)

        if lengths.sum() > 0:
            w = lengths / lengths.sum()
        elif n > 0:
            w = np.ones(n, dtype=float) / n
        else:
            w = np.array([], dtype=float)

        omega = np.full(n, 2.0 * np.pi * k, dtype=float)

        rng = np.random.default_rng(seed)
        if random_phase:
            phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
        else:
            phi = np.zeros(n, dtype=float)

        return PerturbationParams(w=w, omega=omega, phi=phi)

    def global_tortuosity(self, vessels=None):
        if vessels is None:
            vessels = self.vessels.values()
        Ts = [v['tortuosity'] for v in vessels]
        Ls = [v['length'] for v in vessels]
        if len(Ts) == 0:
            return 0.0
        total_L = sum(Ls)
        return _tortuosity_numba(Ts, Ls)
    
    def global_calibre(self, vessels=None):
        if vessels is None:
            vessels = self.vessels.values()
        Cs = [v['calibre'] for v in vessels]
        Ls = [v['length'] for v in vessels]
        if len(Cs) == 0:
            return 0.0
        return _calibre_numba(Cs, Ls)

    def overlay_skeleton_on_canva(self, vessels, mask_shape, color=255):
        canva = np.zeros(mask_shape, dtype=np.uint8)
        for vessel in vessels:
            for x, y in vessel:
                xi = int(round(x))
                yi = int(round(y))
                if 0 <= yi < canva.shape[0] and 0 <= xi < canva.shape[1]:
                    canva[yi, xi] = color
        return canva
    
    def overlay_distance_transform_on_canva(self, vessels, widths, mask_shape, fill=0.0):
        canva = np.full(mask_shape, fill, dtype=np.float32)
        for vessel, vessel_width in zip(vessels, widths):
            for (x, y), w in zip(vessel, vessel_width):
                xi = int(round(x))
                yi = int(round(y))
                if 0 <= yi < canva.shape[0] and 0 <= xi < canva.shape[1]:
                    canva[yi, xi] = w
        return canva

    def reconstruct_mask(self, skeleton, distance_transform):

        out = np.zeros_like(skeleton, dtype=bool)
        coords = np.argwhere(skeleton)

        for y, x in coords:  # for 3D; for 2D use y, x
            r = int(np.ceil(distance_transform[y, x]))
            yy, xx = np.ogrid[
                max(0, y-r):min(skeleton.shape[0], y+r+1),
                max(0, x-r):min(skeleton.shape[1], x+r+1),
            ]
            mask = (yy - y)**2 + (xx - x)**2 <= r**2
            out[
                max(0, y-r):min(skeleton.shape[0], y+r+1),
                max(0, x-r):min(skeleton.shape[1], x+r+1),
            ] |= mask

        return out

    def _build_perturb_cache(self, vessels):
        v_list = List()
        s_list = List()
        n_list = List()

        for v in vessels:
            p = np.asarray(v, dtype=np.float64)
            v_list.append(p)
            s_list.append(_arc_param_numba(p))
            n_list.append(_normal_numba(p))

        return v_list, s_list, n_list

    def solve_for_tortuosity(self, target_val, eps=1e-12, max_iter=80, vessels=None, skeleton=None):
        if vessels is None:
            vessels = list(self.vessels.values())
        if skeleton is None:
            skeleton = self.retina.skeleton

        T0 = self.global_tortuosity(vessels)

        if abs(T0 - target_val) < eps:
            print(f"Current tortuosity {T0:.6f} is already within eps={eps} of target {target_val:.6f}.")
            return vessels

        if target_val < T0:
            return self._solve_straightening_tortuosity(target_val, eps, max_iter, vessels)
        else:
            return self._solve_sinusoidal_tortuosity(target_val, eps, max_iter, vessels)
    
    def _bisection_root(self, f, eps=1e-12, max_iter=80):
        a0 = 0.0
        fa0 = f(a0)
        if abs(fa0) < eps:
            return a0

        a1 = 1e-6
        f1 = f(a1)

        for _ in range(60):
            if fa0 * f1 <= 0.0:
                break
            a1 *= 2.0
            f1 = f(a1)
        else:
            warnings.warn("Root bracketing failed.")
            return a1

        lo, hi = a0, a1
        flo = fa0
        root = hi

        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            fm = f(mid)

            if abs(fm) < eps:
                return mid

            if flo * fm <= 0.0:
                hi = mid
            else:
                lo = mid
                flo = fm

            root = 0.5 * (lo + hi)

        warnings.warn("Bisection did not converge.")
        return root
    
    def _solve_straightening_tortuosity(self, target_val, eps, max_iter, vessels):
        vessel_coords = [v['coords'] for v in vessels]
        v_list, _, _ = self._build_perturb_cache(vessel_coords)

        if target_val <= 1.0 + eps:
            return self._reconstruct_straightened(v_list, vessels, A_star=1.0)

        def f(alpha):
            total_L = 0.0
            total_T = 0.0
            for i in range(len(v_list)):
                out = _straighten_vessel(v_list[i], alpha)
                x = out[:, 0]
                y = out[:, 1]
                li = _Li_numba(x, y)
                if li == 0.0:
                    continue
                di = _Di_numba(x, y)
                if di == 0.0:
                    continue
                total_L += li
                total_T += (li / di) * li
            return (total_T / total_L if total_L > 0.0 else 0.0) - target_val

        A_star = self._bisection_root(f, eps, max_iter)
        return self._reconstruct_straightened(v_list, vessels, A_star)

    def _solve_sinusoidal_tortuosity(self, target_val, eps, max_iter, vessels):
        vessel_coords = [v['coords'] for v in vessels]
        v_list, s_list, n_list = self._build_perturb_cache(vessel_coords)

        w = np.asarray(self.perturbation_params.w, dtype=np.float64)
        omega = np.asarray(self.perturbation_params.omega, dtype=np.float64)
        phi = np.asarray(self.perturbation_params.phi, dtype=np.float64)

        def f(A):
            return _tortuosity_at_A(v_list, s_list, n_list, w, omega, phi, A) - target_val

        A_star = self._bisection_root(f, eps, max_iter)
        return self._reconstruct_sinusoidal(v_list, s_list, n_list, w, omega, phi, vessels, A_star)
    
    def _reconstruct_straightened(self, v_list, vessels, A_star):
        new_vessels = []
        for i in range(len(v_list)):
            new_coords = _straighten_vessel(v_list[i], A_star)
            new_vessels.append(self._build_vessel_record(new_coords, vessels[i]))
        return new_vessels
    
    def _build_vessel_record(self, coords, old_v):
        vessel_y = coords[:, 0]
        vessel_x = coords[:, 1]

        li = _Li_numba(coords[:, 0], coords[:, 1])
        di = _Di_numba(coords[:, 0], coords[:, 1])
        ti = li / di if di > 0.0 else 0.0

        return {
            'coords': coords,
            'length': li,
            'chord': di,
            'tortuosity': ti,
            'calibre': old_v['calibre'],
            'width': old_v['width'],
            'start_node': (vessel_y[0], vessel_x[0]),
            'end_node': (vessel_y[-1], vessel_x[-1]),
        }
    
    def _reconstruct_sinusoidal(self, v_list, s_list, n_list, w, omega, phi, vessels, A_star):
        new_vessels = []
        for i in range(len(v_list)):
            new_coords = _perturb_vessel_cached(
                v_list[i], s_list[i], n_list[i], A_star, w[i], omega[i], phi[i]
            )
            new_vessels.append(self._build_vessel_record(new_coords, vessels[i]))
        return new_vessels

    def solve_for_calibre(self, target_val, vessels=None):
        if vessels is None:
            vessels = list(self.vessels.values())

        lengths = np.array([v['length'] for v in vessels], dtype=np.float64)
        calibres = np.array([v['calibre'] for v in vessels], dtype=np.float64)

        if lengths.sum() == 0.0:
            return vessels

        current_val = _calibre_numba(calibres, lengths)
        if current_val == 0.0:
            return vessels
        scale = target_val / current_val
        new_vessels = []
        for v in vessels:
            new_vessels.append({
                'start_node': v['start_node'],
                'end_node': v['end_node'],
                'coords': np.asarray(v['coords'], dtype=np.float64),
                'length': v['length'],
                'chord': v['chord'],
                'tortuosity': v['tortuosity'],
                'calibre': v['calibre'] * scale,
                'width': np.asarray(v['width'], dtype=np.float64) * scale,
            })

        return new_vessels

    def reconstruct_masks(self, vessels):

        mask_shape = self.retina.skeleton.shape
        coords_list = [v['coords'] for v in vessels]
        width_list = [v['width']/2.0 for v in vessels]

        new_skeleton = self.overlay_skeleton_on_canva(coords_list, mask_shape)
        new_distance_transform = self.overlay_distance_transform_on_canva(
            coords_list, width_list, mask_shape
        )
        new_mask = self.reconstruct_mask(new_skeleton, new_distance_transform)
        return new_skeleton, new_distance_transform, new_mask

    def solve_for_tortuosity_and_calibre(self, target_tortuosity, target_calibre, eps=1e-12, max_iter=80):
        vessels = list(self.vessels.values())
        skeleton = self.retina.skeleton
        new_vessels = self.solve_for_tortuosity(target_tortuosity, eps, max_iter, vessels, skeleton)
        new_vessels = self.solve_for_calibre(target_calibre, new_vessels)

        return new_vessels
