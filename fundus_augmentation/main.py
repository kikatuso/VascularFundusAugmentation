

from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from utils import TortuositySolver, reconstruct_fundus

class Retina:
    def __init__(self, skeleton, vessel_mask, distance_transform=None):
        self.skeleton = skeleton
        self.mask = vessel_mask
        self.distance_transform = distance_transform if distance_transform is not None else self.generate_distance_transform(vessel_mask)

    def generate_distance_transform(self, mask):
        return distance_transform_edt(mask)
        
def calculate_calibre_and_tortuosity(vessel_mask,skeleton=None,verbose=False):
    if skeleton is None:
        print("Calculating skeleton for calibre and tortuosity measurement...")
        skeleton = skeletonize(vessel_mask)
    retina = Retina(skeleton = skeleton,vessel_mask = vessel_mask)
    solver = TortuositySolver(retina)
    tortuosity = solver.global_tortuosity()
    calibre = solver.global_calibre()
    if verbose:
        print(f"Tortuosity: {tortuosity:.4f}, Calibre: {calibre:.4f}")
    return tortuosity,calibre

def reconstruct_for_calibre_and_tortuosity(skeleton, vessel_mask, target_tortuosity, 
                                    target_calibre,
                                    drop_vessels=False,
                                    n_drop=0,
                                    min_drop_length=10,
                                    drop_probability=1.0,
                                    calculate_new_values=True,
                                    verbose = False):
    out = {}
    retina = Retina(skeleton = skeleton,vessel_mask = vessel_mask)
    tortuosity_solver = TortuositySolver(retina, drop_terminal_vessels=drop_vessels, n_drop=n_drop, min_length=min_drop_length, drop_probability=drop_probability)
    new_vessels = tortuosity_solver.solve_for_tortuosity_and_calibre(target_tortuosity, target_calibre)
    new_skeleton, new_distance_transform, new_mask = tortuosity_solver.reconstruct_masks(new_vessels)
    out = {
        'old_vessels': tortuosity_solver.vessels,
        'new_vessels': new_vessels,
        'new_skeleton': new_skeleton,
        'new_distance_transform': new_distance_transform,
        'new_mask': new_mask,
    }
    if calculate_new_values:
        achieved_tortuosity = tortuosity_solver.global_tortuosity(new_vessels)
        achieved_calibre = tortuosity_solver.global_calibre(new_vessels)
        if verbose:
            print(f"Achieved Tortuosity: {achieved_tortuosity:.4f}, Achieved Calibre: {achieved_calibre:.4f}") 
        out['achieved_tortuosity'] = achieved_tortuosity
        out['achieved_calibre'] = achieved_calibre
    return out 



if __name__ == "__main__":

    from PIL import Image
    import matplotlib.pyplot as plt
    import numpy as np
            

    def open_mask(path):
        return np.array(Image.open(path).convert('L')) > 128
    
    def open_rgb_image(path):
        return np.array(Image.open(path).convert('RGB'))

    img_name = '18_A.png'

    skeleton_path = f'/gpfs3/well/papiez/shared/FivesDataset/train/Skeletons/{img_name}'
    mask_path = f'/gpfs3/well/papiez/shared/FivesDataset/train/Ground truth/{img_name}'
    img_path = f'/gpfs3/well/papiez/shared/FivesDataset/train/Original/{img_name}'
    object_mask_path = f'/gpfs3/well/papiez/shared/FivesDataset/train/object_masks/{img_name}'

    img = open_rgb_image(img_path)
    skeleton = open_mask(skeleton_path)
    mask = open_mask(mask_path)
    object_mask = open_mask(object_mask_path)

    current_tortuosity, current_calibre = calculate_calibre_and_tortuosity(mask, skeleton, verbose=True)
    target_tortuosity = current_tortuosity * 1.5
    target_calibre = current_calibre * 0.8
    print(f"Target Tortuosity: {target_tortuosity:.4f}, Target Calibre: {target_calibre:.4f}")

    result = reconstruct_for_calibre_and_tortuosity(skeleton, mask, target_tortuosity, target_calibre,
                                    drop_vessels=True,
                                    n_drop=30,
                                    min_drop_length=15,
                                    drop_probability=1.0,
                                    calculate_new_values=True,
                                    verbose=True)

    new_skeleton = result['new_skeleton']
    new_distance_transform = result['new_distance_transform']
    new_mask = result['new_mask']
    achieved_tortuosity = result['achieved_tortuosity']
    achieved_calibre = result['achieved_calibre']
    print(f"Achieved Tortuosity: {achieved_tortuosity:.4f}, Achieved Calibre: {achieved_calibre:.4f}")

    print("Reconstruction complete. Displaying results...")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(new_mask, cmap='gray')
    axes[0].set_title("Reconstructed Mask")
    axes[0].axis('off')
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title("Original Mask")
    axes[1].axis('off')
    plt.savefig("mask_comparison.png")
    plt.show()


    img_recon = reconstruct_fundus(
        rgb_image=img,
        old_vessels = result['old_vessels'],
        new_vessels = result['new_vessels'],
        object_mask=object_mask,
        distance_transform=new_distance_transform,
        skeleton=new_skeleton)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    axes[1].imshow(img_recon)
    axes[1].set_title("Reconstructed Image")
    axes[1].axis('off')
    plt.savefig("reconstruction_result.png")
    plt.show()