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
import torchvision.transforms as T



DEVICE = 'cuda'
dir = 'output_raft_things_vid_ode_hill/'
os.makedirs(dir, exist_ok=True)
def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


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

def viz(img, flo, c):
    img = img[0].permute(1,2,0).cpu().numpy()
    flo = flo[0].permute(1,2,0).cpu().numpy()

    
    # map flow to rgb image
    flo_img = flow_viz.flow_to_image(flo)
    # img_flo = np.concatenate([img, flo], axis=0)

    cv2.imwrite(dir+str(c)+'.png', flo_img[:, :, [2,1,0]])
    return flo

    # import matplotlib.pyplot as plt
    # plt.imshow(img_flo / 255.0)
    # plt.show()

    # cv2.imshow('image', img_flo[:, :, [2,1,0]]/255.0)
    # cv2.waitKey()


def demo(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))

    model = model.module
    model.to(DEVICE)
    model.eval()
    with torch.no_grad():
        images = glob.glob(os.path.join(args.path, '*.png')) + \
                 glob.glob(os.path.join(args.path, '*.jpg'))
        
        images = sorted(images)
        c = 0
        total_flows = []
        for imfile1, imfile2 in zip(images[:-1], images[1:]):
        # for imfile1, imfile2 in zip(images[:69], images[1:70]):
            c+=1
            print(c)
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            # image1 = load_image_resize(imfile1)
            # image2 = load_image_resize(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(image1, image2, iters=20, test_mode=True)
            flo = viz(image1, flow_up, c)
            total_flows.append(flo)

        total_flows = np.stack(total_flows)
        np.save('flo_vid_ode_hill.npy', total_flows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/raft-things.pth', help="restore checkpoint")
    parser.add_argument('--path', default='/hdd2/hiran/NeRF/Vid-ODE/final_results', help="dataset for evaluation")
    # parser.add_argument('--path', default='/hdd2/hiran/NeRF/OpenSTL/examples/2', help="dataset for evaluation")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    demo(args)
