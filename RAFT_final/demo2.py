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

def load_image_resize(imfile, target_size=(400, 400)):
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

def demo(args, thresh=0.3):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))

    model = model.module
    model.to(DEVICE)
    model.eval()
    dir = 'output_raft_things_demo2_{}_dnerf_close_50/'.format(str(thresh))
    os.makedirs(dir, exist_ok=True)
    with torch.no_grad():
        images = glob.glob(os.path.join(args.path, '*.png')) + \
                 glob.glob(os.path.join(args.path, '*.jpg'))
        
        images = sorted(images)
        c = 0
        all_occ = []
        for imfile1, imfile2 in zip(images[:-1], images[1:]):
            c+=1
            print(c)
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            # image1 = load_image_resize(imfile1)
            # image2 = load_image_resize(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            _, flow12 = model(image1, image2, iters=24, test_mode=True)
            _, flow21 = model(image2, image1, iters=24, test_mode=True)

            coords0 = coords_grid(1, image1.shape[2], image1.shape[3], 'cuda').cuda()
            coords1 = coords0 + flow12
            coords2 = coords1 + bilinear_sampler(flow21, coords1.permute(0,2,3,1))

            err = (coords0 - coords2).norm(dim=1)
            occ = (err[0] > thresh).float().cpu().numpy()
            kernel = np.ones((50,50),np.uint8)
            occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, kernel)
            all_occ.append(occ)

            cv2.imwrite(dir+str(c)+'.png', occ*255.0)

            # cv2.imshow('occ', occ)
            # cv2.waitKey()
        # np.save('occ_dnerf.npy', np.stack(all_occ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/raft-things.pth', help="restore checkpoint")
    # parser.add_argument('--path', default='/hdd2/hiran/NeRF/DyNeRF-ODE_latent_dyn_var_position_vel_static_latent/logs_bowl_multi_cam/static_lat_200_2D_decoder_1layers_lips_prod_16_seqs_render/pitcher_base/renderonly_path_000000_loc_pos_vel_ckpt_630k/estim',help="dataset for evaluation")
    parser.add_argument('--path', default='/hdd2/hiran/NeRF/D-NeRF_multi_seq/logs_bowl_multi_cam_16_seqs_render/pitcher_base/renderonly_path_399999_r_1538/estim', help="dataset for evaluation")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    demo(args)