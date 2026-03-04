import numpy as np
import torch
import torch.nn.functional as F

# Function to calculate IoU between two masks
def calculate_iou(mask1, mask2, threshold=0.5):
    """
    Calculates the Intersection over Union (IoU) for two masks.
    Args:
        mask1 (torch.Tensor or np.array): The first flow mask, non-binary.
        mask2 (torch.Tensor or np.array): The second flow mask, non-binary.
        threshold (float): Value above which pixels are considered foreground.
        
    Returns:
        float: The IoU score.
    """
    # mask1 = mask1 / 255.0
    # mask2 = mask2 / 255.0
    # Convert to binary masks by thresholding (assuming non-white areas are foreground)
    mask1_binary = (mask1 > threshold).float()
    mask2_binary = (mask2 > threshold).float()

    # Compute the intersection and union
    intersection = torch.sum(mask1_binary * mask2_binary)
    union = torch.sum(mask1_binary) + torch.sum(mask2_binary) - intersection

    # Avoid division by zero
    if union == 0:
        # return 0.0
        return -1

    # Compute IoU
    iou = intersection / union
    return iou.item()

# Example: Assuming you have two video masks (as lists or batches of frames)
# video_mask1 = torch.randn(10, 800, 800, 3)  # Example: 10 frames of size 800x800 with 3 channels
# video_mask2 = torch.randn(10, 800, 800, 3)  # Another video with similar shape
video_mask1 = np.load('flo_gt_hill.npy')
video_mask2 = np.load('flo_vid_ode_hill.npy')
video_mask1 = torch.tensor(video_mask1)[2:]
video_mask2 = torch.tensor(video_mask2)

# print(video_mask1.shape)
# print(video_mask2.shape)
# exit()
# Iterate through the frames and compute IoU for each pair
ious = []
for frame_idx in range(video_mask1.shape[0]):
    mask1_frame = video_mask1[frame_idx]  # Shape: (800, 800, 3)
    mask2_frame = video_mask2[frame_idx]  # Shape: (800, 800, 3)
    # print(mask1_frame.shape)
    # print(mask2_frame.shape)
    # exit()
    # Step 1: Reshape the larger mask to the format (1, channels, height, width)
    mask1_frame = mask1_frame.permute(2, 0, 1).unsqueeze(0)  # Shape: (1, 2, 800, 800)

    # Step 2: Use interpolate to resize the mask to the shape of mask2 (400, 400, 2)
    # mask1_frame = F.interpolate(mask1_frame, size=(400, 400), mode='bilinear', align_corners=False)
    mask1_frame = F.interpolate(mask1_frame, size=(128, 128), mode='bilinear', align_corners=False)

    # Step 3: Convert back to original shape (400, 400, 2)
    mask1_frame = mask1_frame.squeeze(0).permute(1, 2, 0)  # Shape: (400, 400, 2)
    
    # If the mask has multiple channels, you may need to convert to grayscale or sum across channels
    # mask1_gray = mask1_frame.mean(dim=-1)  # Convert to grayscale by averaging across the channels
    # mask2_gray = mask2_frame.mean(dim=-1)  # Same for the second mask
    mask1_gray = torch.sqrt(mask1_frame[..., 0]**2 + mask1_frame[..., 1]**2)  # Shape: (H, W)
    mask2_gray = torch.sqrt(mask2_frame[..., 0]**2 + mask2_frame[..., 1]**2)  # Shape: (H, W)

    # epsilon = 1e-8
    # mask1_gray = mask1_gray.max() + epsilon
    # mask2_gray = mask2_gray.max() + epsilon

    # mask1_frame = mask1_frame / mask1_gray[..., None]  # Shape: (H, W, 2)
    # mask2_frame = mask2_frame / mask2_gray[..., None]  # Shape: (H, W, 2)
    # mask1_frame = mask1_frame / mask1_gray
    # mask2_frame = mask2_frame / mask1_gray
    # print(mask2_frame.max())
    # print(mask1_frame.max())
    # exit()
    
    # Calculate IoU for the corresponding frames
    # iou = calculate_iou(mask1_frame, mask2_frame)
    iou = calculate_iou(mask1_gray, mask2_gray)
    if iou >= 0:
        ious.append(iou)

# Print the IoU values for each frame
for idx, iou in enumerate(ious):
    print(f"Frame {idx+1} IoU: {iou:.4f}")



print("Avg IOU: ", np.mean(np.array(ious)))