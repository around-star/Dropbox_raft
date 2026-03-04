import sys
sys.path.append('core')

import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image

from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder
from utils.utils import InputPadder, coords_grid, bilinear_sampler
import torchvision.transforms as T

DEVICE = 'cuda'

def load_image_resize(imfile, target_size=(507, 676)):
    """
    Load an image from a file, resize it, and convert it to a tensor.
    
    Args:
        imfile (str): Path to the image file.
        target_size (tuple): Desired output size (height, width) for resizing.
        
    Returns:
        torch.Tensor: The resized image as a tensor with shape (1, channels, height, width).
    """
    # Load the image using PIL
    img = Image.open(imfile)

    # Resize the image to the target size (height, width)
    resize_transform = T.Resize(target_size)
    img_resized = resize_transform(img)

    # Convert the image to a numpy array and then to a tensor
    img_array = np.array(img_resized).astype(np.uint8)
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()

    # Add a batch dimension and move the tensor to the correct device (assumed DEVICE is defined)
    return img_tensor[None].to(DEVICE)


def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

def viz(img, flo, c, dir):
    img = img[0].permute(1,2,0).cpu().numpy()
    flo = flo[0].permute(1,2,0).cpu().numpy()

    
    # map flow to rgb image
    flo_img = flow_viz.flow_to_image(flo)
    # img_flo = np.concatenate([img, flo], axis=0)

    cv2.imwrite(dir+str(c)+'_flow.png', flo_img[:, :, [2,1,0]])
    return flo


def warp_flow(img, flow):
    h, w = flow.shape[:2]
    flow_new = flow.copy()
    flow_new[:,:,0] += np.arange(w)
    flow_new[:,:,1] += np.arange(h)[:,np.newaxis]

    res = cv2.remap(img, flow_new, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    return res


def compute_fwdbwd_mask(fwd_flow, bwd_flow):
    alpha_1 = 0.5
    alpha_2 = 0.5

    bwd2fwd_flow = warp_flow(bwd_flow, fwd_flow)
    fwd_lr_error = np.linalg.norm(fwd_flow + bwd2fwd_flow, axis=-1)
    fwd_mask = fwd_lr_error < alpha_1  * (np.linalg.norm(fwd_flow, axis=-1) \
                + np.linalg.norm(bwd2fwd_flow, axis=-1)) + alpha_2

    fwd2bwd_flow = warp_flow(fwd_flow, bwd_flow)
    bwd_lr_error = np.linalg.norm(bwd_flow + fwd2bwd_flow, axis=-1)

    bwd_mask = bwd_lr_error < alpha_1  * (np.linalg.norm(bwd_flow, axis=-1) \
                + np.linalg.norm(fwd2bwd_flow, axis=-1)) + alpha_2

    return fwd_mask, bwd_mask


def demo(args, thresh=0.3):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))

    model = model.module
    model.to(DEVICE)
    model.eval()
    # dir_fwd = 'flame_steak_0_fwd_mononerf_code/'
    # os.makedirs(dir_fwd, exist_ok=True)
    # dir_bwd = 'flame_steak_0_bwd_mononerf_code/'
    # os.makedirs(dir_bwd, exist_ok=True)
    with torch.no_grad():
        images = glob.glob(os.path.join(args.path, '*.png')) + \
                 glob.glob(os.path.join(args.path, '*.jpg'))
        
        images = sorted(images)
        c = 0
        all_mask_fwd = []
        all_mask_bwd = []
        all_flo_fwd = []
        all_flo_bwd = []
        for imfile1, imfile2 in zip(images[:-1], images[1:]):
            c+=1
            print(c)
            # image1 = load_image(imfile1)
            # image2 = load_image(imfile2)

            image1 = load_image_resize(imfile1)
            image2 = load_image_resize(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            
            _, flow12 = model(image1, image2, iters=24, test_mode=True)
            _, flow21 = model(image2, image1, iters=24, test_mode=True)

            flow_fwd = padder.unpad(flow12[0]).cpu().numpy().transpose(1, 2, 0)
            flow_bwd = padder.unpad(flow21[0]).cpu().numpy().transpose(1, 2, 0)

            all_flo_fwd.append(flow_fwd)
            all_flo_bwd.append(flow_bwd)

            mask_fwd, mask_bwd = compute_fwdbwd_mask(flow_fwd, flow_bwd)

            all_mask_fwd.append(mask_fwd)
            all_mask_bwd.append(mask_bwd)

            # cv2.imwrite(dir_fwd+str(c)+'.png', mask_fwd*255.0)
            # cv2.imwrite(dir_bwd+str(c)+'.png', mask_bwd*255.0)

            # cv2.imshow('occ', occ)
            # cv2.waitKey()
        # np.save('occ_dnerf.npy', np.stack(all_occ))
        all_flo_fwd = np.stack(all_flo_fwd)
        all_flo_bwd = np.stack(all_flo_bwd)
        all_mask_fwd = np.stack(all_mask_fwd)
        all_mask_bwd = np.stack(all_mask_bwd)

        flo_fwd = {"flow":all_flo_fwd, "mask":all_mask_fwd}
        flo_bwd = {"flow":all_flo_bwd, "mask":all_mask_bwd}
        np.savez('/hdd2/hiran/NeRF/datasets/flame_steak_mononerf/17/flo_fwd.npz', flo_fwd)
        np.savez('/hdd2/hiran/NeRF/datasets/flame_steak_mononerf/17/flo_bwd.npz', flo_bwd)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/raft-things.pth', help="restore checkpoint")
    # parser.add_argument('--path', default='/hdd2/hiran/NeRF/DyNeRF-ODE_latent_dyn_var_position_vel_static_latent/logs_bowl_multi_cam/static_lat_200_2D_decoder_1layers_lips_prod_16_seqs_render/pitcher_base/renderonly_path_000000_loc_pos_vel_ckpt_630k/estim',help="dataset for evaluation")
    parser.add_argument('--path', default='/hdd2/hiran/NeRF/datasets/flame_steak_mononerf/17/images', help="dataset for evaluation")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    demo(args)