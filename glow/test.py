from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi

import torch
from torch.nn import functional as F
from torchvision import datasets, transforms, utils
from math import log, pi, exp
from glow_cond_concat_only_CL import Glow_only_CL
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.lines import Line2D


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

'''def find_nearest_neighbours(query_images, loader):
    """
    Find the nearest neighbour of a query image in a dataset.
    Args:
        query_image: The image to find the nearest neighbour for.
        loader: DataLoader for the dataset.
    Returns:
        The nearest neighbour image.
    """

    images, _ = next(iter(loader))
    images = images.to(device)
    query_vectors = query_images.view(query_images.size(0), -1).to(device)
    vectors = images.view(images.size(0), -1).to(device)
    

    # Compute L2 distances in a vectorized way
    # Compute (x - y)^2 = x^2 + y^2 - 2xy using broadcasting
    query_sq = query_vectors.pow(2).sum(dim=1, keepdim=True)
    images_sq = vectors.pow(2).sum(dim=1).unsqueeze(0)
    cross_term = query_vectors @ vectors.T

    dists = query_sq - 2 * cross_term + images_sq
    
    # Find nearest neighbor indeces
    nearest_indeces = torch.argmin(dists, dim=1).to(device)
    

    return images[nearest_indeces]'''

def find_nearest_neighbours(query_images, dataset_images):
    # Ensure the tensors are on the same device
    assert query_images.device == dataset_images.device

    # Reshape batch1 to (10, 1, 1, 32, 32) and batch2 to (1, 60000, 1, 32, 32)
    # This allows broadcasting across the batch dimensions
    '''query_images = query_images.unsqueeze(1)  # Shape: [10, 1, 1, 32, 32]
    dataset_images = dataset_images.unsqueeze(0)  # Shape: [1, 60000, 1, 32, 32]'''
    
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
    

    #dataset_images = dataset_images.squeeze(0)  # Remove the first dimension
    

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

    # Preprocess dataset images
    n_bins = 2.0 ** args["n_bits"]
    '''dataset_images = dataset_images * 255


    datset_images = dataset_images / n_bins - 0.5

    # Uniform dequantization applied
    dataset_images_deq = dataset_images + torch.rand_like(dataset_images) / n_bins'''

    with torch.no_grad():
        labels = torch.tensor([i for i in range(10)]).to(device)
        print(labels)
        one_hot_label_sample = F.one_hot(labels, num_classes=10).float()
        img_list = []
        nearest_neighbours = []

        for label in range(args["n_sample"]):
            for idx, (image, one_hot_label) in enumerate(dataset):
                if one_hot_equal(one_hot_label, one_hot_encode(label)):
                    image = image.to(device)
                    one_hot_label = one_hot_label.to(device)
                    
                    image = image.unsqueeze(0).to(device)
                    one_hot_label = one_hot_label.unsqueeze(0).to(device)

                    # Preprocess image
                    image_deq = image * 255
                    image_deq = image_deq / n_bins - 0.5
                    _, _, z_list = model.forward(image_deq + torch.rand_like(image) / n_bins, # Uniform dequantization applied
                                                 one_hot_label)
                    
                    #_, _, z_list = model.forward(image, one_hot_label)
                    z_sample = []
                    for z in z_list:
                        z_batch = z.repeat(args["n_sample"], 1, 1, 1) # Same z repeated 10 times
                        z_sample.append(z_batch.to(device))
                        #print(z_batch.shape)
                    #exit(0)
                    img_tensor = model.reverse(z_sample, one_hot_label_sample)
                   
                    nearest_neighbours_tensor = find_nearest_neighbours(img_tensor, dataset_images)

                    # Stack along a new dimension (dim=1) to make image pairs
                    # [Generated image | Nearest neighbour in the dataset]
                    paired_images = torch.stack([img_tensor, nearest_neighbours_tensor], dim=1)
                    nearest_neighbours.append(paired_images)
                    img_tensor = torch.cat([image, img_tensor], dim=0)  # Concatenate along the batch dimension
                    
                    img_list.append(img_tensor)


                    break
                

        #exit(0)
        img_stack = torch.stack(img_list, dim=0).detach().cpu()  # Concatenate along the batch dimension
        nearest_neighbours_stack = torch.stack(nearest_neighbours, dim=0).detach().cpu()  # Concatenate along the batch dimension
        #print(img_stack[0][1])
        #exit(0)
        img_numpy = img_stack.numpy()
        nearest_neighbours_numpy = nearest_neighbours_stack.numpy()

        
        # Iterate over the 10 classes
        '''for i in range(img_numpy.shape[0]):
            # Iterate over the samples generated from the same z
            for j in range(img_numpy.shape[1]):
                img = img_numpy[i][j].transpose(1, 2, 0) # Convert to (H, W, C) format

                img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)  # Normalize to [0, 255]

                if img.shape[2] == 1:
                    img = img.squeeze(2)  # (H, W, 1) → (H, W)
                
                #img_pil = Image.fromarray(img)

                #img_pil.save(f"./samples_cond_only_CL/prove/prova_{j}.png")'''
            #break

        #exit(0)

        #fig, axes = plt.subplots(10, 11, figsize=(15, 12))

        images_reshaped = img_numpy.reshape(-1, 32, 32)
        nearest_neighbours_reshaped = nearest_neighbours_numpy.reshape(10, 20, 32, 32)
        print(images_reshaped.shape)
        
        # Create figure
        fig1 = plt.figure(figsize=(11, 10))  # Width x Height in inches

        # Create ImageGrid
        grid1 = ImageGrid(fig1, 111,  # 111 = 1x1 subplot
                        nrows_ncols=(10, 11),
                        axes_pad=0.1,
                        share_all=True,
                        cbar_mode=None)

        # Populate grid1
        for ax, img in zip(grid1, images_reshaped):
            ax.imshow(img, cmap='gray', interpolation='nearest')
            ax.axis('off')
        
        # Save the figure
        plt.savefig("./samples_cond_only_CL/thesis_figures/prova2.png", bbox_inches='tight', dpi=300)

        for i in range(10):
            fig2 = plt.figure(figsize=(2, 10))  # Width x Height in inches
            # Create ImageGrid
            grid2 = ImageGrid(fig2, 111,  # 111 = 1x1 subplot
                            nrows_ncols=(10, 2),
                            axes_pad=0.1,
                            share_all=True,
                            cbar_mode=None)
            # Populate grid2
            for ax, img in zip(grid2, nearest_neighbours_reshaped[i]):
                ax.imshow(img, cmap='gray', interpolation='nearest')
                ax.axis('off')
            # Save the figure
            plt.savefig(f"./samples_cond_only_CL/nearest_neighbours/class_{i}.png", bbox_inches='tight', dpi=300)

        '''# Draw vertical line **after the first column**
        # The first column's axes are grid[0], grid[11], grid[22], ... grid[99]
        # To get x-position, use grid[0] axes right edge
        pos = grid[0].get_position()
        x = pos.x1  # right edge of first column

        # Add vertical line spanning whole figure height
        line = Line2D([x, x], [0, 1], transform=fig.transFigure, color='black', linewidth=2)
        fig.lines.append(line)'''

        plt.close()

        