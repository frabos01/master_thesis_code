from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi

import torch
from torch.nn import functional as F
from torchvision import datasets, transforms, utils
from math import log, pi, exp
from glow_cond_concat_only_CL import Glow_only_CL, calc_z_shapes
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid


parser = {}
parser["n_flow"]= 8
parser["n_block"]= 3
parser["affine"]= action=True
parser["n_bits"]= 8
parser["img_size"]= 32
parser["n_channels"]= 1
parser["temp"]= 0.7
parser["n_sample"]= 10
parser["path"]=(r"./data")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def one_hot_encode(target):
    """
    One hot encode with fixed 10 classes
    Args: target           - the target labels to one-hot encode
    Retn: one_hot_encoding - the OHE of this tensor
    """
    num_classes = 10
    one_hot_encoding = F.one_hot(torch.tensor(target),num_classes).to(torch.float32)

    return one_hot_encoding

def one_hot_equal(tensor1, tensor2):
    # Check if shapes are equal
    if tensor1.shape != tensor2.shape:
        return False

    # Check if each tensor has exactly one '1' and rest '0's
    if torch.sum(tensor1) != 1 or torch.sum(tensor2) != 1:
        return False

    # Get the index of the '1' in each tensor and compare
    return torch.argmax(tensor1) == torch.argmax(tensor2)


def find_nearest_neighbours(query_images, dataset_images):
    # Ensure the tensors are on the same device
    assert query_images.device == dataset_images.device
    
    # Normalize query images
    # Compute per-image min and max
    min_vals = query_images.view(query_images.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
    max_vals = query_images.view(query_images.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)

    # Normalize each image individually to [0, 1]
    normalized_query_images = (query_images - min_vals) / (max_vals - min_vals)  # add epsilon to avoid division by zero

    # Compute squared differences (broadcasting happens here)
    squared_diff = (normalized_query_images.unsqueeze(1) - dataset_images.unsqueeze(0)) ** 2   # Shape: [10, 60000, 1, 32, 32]
    

    # Sum over the last three dimensions (1, 32, 32) to get squared L2 distances
    sum_squared_diff = squared_diff.sum(dim=(-3, -2, -1))  # Shape: [10, 60000]
    

    # Take the square root to get L2 distances
    #l2_dists = torch.sqrt(sum_squared_diff)  # Shape: [10, 60000]
    nearest_indeces = torch.argmin(sum_squared_diff, dim=1).to(device)
    
    

    return dataset_images[nearest_indeces]

if __name__ == "__main__":
    args = parser
    print(args)

    model = Glow_only_CL(
        args["n_channels"], args["n_flow"], args["n_block"]
    )

    
    model = model.to(device)

    # Load best model
    model.load_state_dict(torch.load("./model_concat_only_CL/model_fashionmnist.pth", map_location=device, weights_only=True))

    transform = transforms.Compose(
        [
            #transforms.Pad(2),
            transforms.Resize(args["img_size"]),
            transforms.CenterCrop(args["img_size"]),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.FashionMNIST((r"./data"), transform=transform, target_transform=one_hot_encode, download=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    dataset_images, dataset_labels = next(iter(loader))
    dataset_images = dataset_images.to(device)
    dataset_labels = dataset_labels.to(device)

 

    with torch.no_grad():
        labels = torch.tensor([i for i in range(10)]).to(device)
        print(labels)
        one_hot_label_sample = F.one_hot(labels, num_classes=10).float()
        nearest_neighbours = []

        z_sample = []
        z_shapes = calc_z_shapes(args["n_channels"], args["img_size"], args["n_flow"], args["n_block"])

        for z in z_shapes:
            z_new = torch.randn(args["n_sample"], *z) * args["temp"]
            z_sample.append(z_new.to(device))


        img_tensor = model.reverse(z_sample, one_hot_label_sample)
        
        nearest_neighbours_tensor = find_nearest_neighbours(img_tensor, dataset_images)

        # Stack along a new dimension (dim=1) to make image pairs
        # [Generated image | Nearest neighbour in the dataset]
        paired_images = torch.stack([img_tensor, nearest_neighbours_tensor], dim=1)
        #nearest_neighbours.append(paired_images)
        

        #exit(0)
        #nearest_neighbours_stack = torch.stack(nearest_neighbours, dim=0).detach().cpu()  # Concatenate along the batch dimension
        #print(img_stack[0][1])
        #exit(0)
        paired_images_numpy = paired_images.cpu().detach().numpy()
        paired_images_numpy = paired_images_numpy.transpose(1, 0, 2, 3, 4)

        
    
        paired_images_reshaped = paired_images_numpy.reshape(20, 32, 32)
        

        fig = plt.figure(figsize=(10, 2))  # Width x Height in inches
        # Create ImageGrid
        grid = ImageGrid(fig, 111,  # 111 = 1x1 subplot
                        nrows_ncols=(2, 10),
                        axes_pad=0.1,
                        share_all=True,
                        cbar_mode=None)
        # Populate grid2
        for ax, img in zip(grid, paired_images_reshaped):
            ax.imshow(img, cmap='gray', interpolation='nearest')
            ax.axis('off')
        # Save the figure
        plt.savefig(f"./samples_cond_only_CL/nearest_neighbours/nearest_neighbours.png", bbox_inches='tight', dpi=300)

        plt.close()