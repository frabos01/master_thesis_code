from tqdm import tqdm
import numpy as np
from PIL import Image
from math import log, sqrt, pi

import torch
from torch import nn, optim
from torch.autograd import Variable, grad
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import torch
from torch import nn
from torch.nn import functional as F
from math import log, pi, exp



logabs = lambda x: torch.log(torch.abs(x))

def split_feature(tensor, type="split"):
    """
    type = ["split", "cross"]
    """
    C = tensor.size(1)
    if type == "split":
        return tensor[:, : C // 2, ...], tensor[:, C // 2 :, ...]
    elif type == "cross":
        return tensor[:, 0::2, ...], tensor[:, 1::2, ...]


class ActNorm(nn.Module):
    def __init__(self, in_channel, logdet=True):
        super().__init__()

        self.loc = nn.Parameter(torch.zeros(1, in_channel, 1, 1))
        self.scale = nn.Parameter(torch.ones(1, in_channel, 1, 1))

        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))
        self.logdet = logdet

    def initialize(self, input):
        with torch.no_grad():
            flatten = input.permute(1, 0, 2, 3).contiguous().view(input.shape[1], -1)
            mean = (
                flatten.mean(1)
                .unsqueeze(1)
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )
            std = (
                flatten.std(1)
                .unsqueeze(1)
                .unsqueeze(2)
                .unsqueeze(3)
                .permute(1, 0, 2, 3)
            )

            self.loc.data.copy_(-mean)
            self.scale.data.copy_(1 / (std + 1e-6))

    def forward(self, input):
        _, _, height, width = input.shape

        if self.initialized.item() == 0:
            self.initialize(input)
            self.initialized.fill_(1)

        log_abs = logabs(self.scale)

        logdet = height * width * torch.sum(log_abs)

        if self.logdet:
            return self.scale * (input + self.loc), logdet

        else:
            return self.scale * (input + self.loc)

    def reverse(self, output):
        return output / self.scale - self.loc


class InvConv2dLU(nn.Module):
    def __init__(self, in_channel):
        super().__init__()

        weight = torch.randn(in_channel, in_channel)
        q, _ = torch.linalg.qr(weight)
        w_p, w_l, w_u = torch.linalg.lu(q.to(torch.float32))
        w_s = torch.diag(w_u)
        w_u = torch.triu(w_u, 1)
        u_mask = torch.triu(torch.ones_like(w_u), 1)
        l_mask = torch.tril(torch.ones_like(w_l), -1)

        self.register_buffer("w_p", w_p)
        self.register_buffer("u_mask", u_mask)
        self.register_buffer("l_mask", l_mask)
        self.register_buffer("s_sign", torch.sign(w_s))
        self.register_buffer("l_eye", torch.eye(l_mask.shape[0]))
        self.w_l = nn.Parameter(w_l)
        self.w_s = nn.Parameter(logabs(w_s))
        self.w_u = nn.Parameter(w_u)

    def forward(self, input):
        _, _, height, width = input.shape

        weight = self.calc_weight()

        out = F.conv2d(input, weight)
        logdet = height * width * torch.sum(self.w_s)
        

        return out, logdet

    def calc_weight(self):
        weight = (
            self.w_p
            @ (self.w_l * self.l_mask + self.l_eye)
            @ ((self.w_u * self.u_mask) + torch.diag(self.s_sign * torch.exp(self.w_s)))
        )

        return weight.unsqueeze(2).unsqueeze(3)

    def reverse(self, output):
        weight = self.calc_weight()
        
        return F.conv2d(output, weight.squeeze().inverse().unsqueeze(2).unsqueeze(3))


class ZeroConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, padding=1):
        super().__init__()

        self.conv = nn.Conv2d(in_channel, out_channel, 3, padding=0)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.scale = nn.Parameter(torch.zeros(1, out_channel, 1, 1))

    def forward(self, input):
        out = F.pad(input, [1, 1, 1, 1], value=1)
        out = self.conv(out)
        out = out * torch.exp(self.scale * 3)

        return out
    
class LinearZeros(nn.Module):
    def __init__(self, in_channels, out_channels, logscale_factor=3):
        super().__init__()

        self.linear = nn.Linear(in_channels, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()

        self.logscale_factor = logscale_factor

        self.log_s = nn.Parameter(torch.zeros(out_channels))

    def forward(self, input):
        output = self.linear(input)
        return output * torch.exp(self.log_s * self.logscale_factor)


class AffineCoupling(nn.Module):
    def __init__(self, in_channels, hidden_channels=512, label_dim=10):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels // 2 + label_dim, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            ZeroConv2d(hidden_channels, in_channels),
        )

        self.net[0].weight.data.normal_(0, 0.05)
        self.net[0].bias.data.zero_()

        self.net[2].weight.data.normal_(0, 0.05)
        self.net[2].bias.data.zero_()

    def forward(self, x, y_onehot):
        
        x1, x2 = x.chunk(2, 1)
        H, W = x2.shape[2], x2.shape[3]
        cond = y_onehot.view(y_onehot.shape[0], 10, 1, 1).expand(-1, -1, H, W)
        
        logs, t = split_feature(self.net(torch.cat([x2, cond], 1)), "cross")
        s = F.sigmoid(logs + 2)
        
        z1 = (x1 + t) * s

        logdet = torch.sum(torch.log(s).view(x.shape[0], -1), 1)
        

        return torch.cat([z1, x2], 1), logdet

    def reverse(self, output, y_onehot):

        out_a, out_b = output.chunk(2, 1)
        cond = y_onehot.view(y_onehot.shape[0], 10, 1, 1).expand(-1, -1, out_b.shape[2], out_b.shape[3])
        
        logs, t = split_feature(self.net(torch.cat([out_b, cond], 1)), "cross")
        s = F.sigmoid(logs + 2)

        in_a = out_a / s - t
        
        input = torch.cat([in_a, out_b], 1)

        return input


class Flow(nn.Module):
    def __init__(self, in_channel):
        super().__init__()

        self.actnorm = ActNorm(in_channel)

        self.invconv = InvConv2dLU(in_channel)

        self.coupling = AffineCoupling(in_channel)

    def forward(self, input, cond):
        out, logdet = self.actnorm(input)
        out, det1 = self.invconv(out)
        out, det2 = self.coupling(out, cond)

        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2

        return out, logdet

    def reverse(self, output, cond):
        input = self.coupling.reverse(output, cond)
        input = self.invconv.reverse(input)
        input = self.actnorm.reverse(input)

        return input


def gaussian_log_p(x, mean, log_sd):
    return -0.5 * log(2 * pi) - log_sd - 0.5 * (x - mean) ** 2 / torch.exp(2 * log_sd)


def gaussian_sample(eps, mean, log_sd):
    return mean + torch.exp(log_sd) * eps


class Block(nn.Module):
    def __init__(self, in_channels, n_flow, split=True, hidden_channels=512, label_dim=10):
        super().__init__()

        squeeze_dim = in_channels * 4

        self.flows = nn.ModuleList()
        for i in range(n_flow):
            self.flows.append(Flow(squeeze_dim))

        self.split = split

        #self.transform_cond = nn.Linear(label_dim, width * width)


        #self.label_embedding = nn.Linear(10, 64)

        if split:
            self.cond_split_prior = nn.Sequential(
            nn.Conv2d(in_channels * 2 + label_dim, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            ZeroConv2d(hidden_channels, in_channels * 4),
            )

            self.cond_split_prior[0].weight.data.normal_(0, 0.05)
            self.cond_split_prior[0].bias.data.zero_()

            self.cond_split_prior[2].weight.data.normal_(0, 0.05)
            self.cond_split_prior[2].bias.data.zero_()
            
        else:
            self.mean = torch.zeros(10, in_channels * 4, 4, 4)
            self.logstd = torch.zeros(10, in_channels * 4, 4, 4)
            for i in range(10):
                mu = nn.Parameter(self.mean[i])
                self.register_parameter(f'mean_{i}', mu)
                logs = nn.Parameter(self.logstd[i])
                self.register_parameter(f'logstd_{i}', logs)

           
            #self.cond_prior = ConditionalPriorNet(in_channel * 4)
    

    def forward(self, input, y_onehot):
        b_size, n_channel, height, width = input.shape
        squeezed = input.view(b_size, n_channel, height // 2, 2, width // 2, 2)
        squeezed = squeezed.permute(0, 1, 3, 5, 2, 4)
        out = squeezed.contiguous().view(b_size, n_channel * 4, height // 2, width // 2)
        
        logdet = 0

        for flow in self.flows:
            out, det = flow(out, y_onehot)
            logdet = logdet + det
        

        if self.split:
            out, z_new = out.chunk(2, 1)
            H, W = out.shape[2], out.shape[3]
            cond = y_onehot.view(y_onehot.shape[0], 10, 1, 1).expand(-1, -1, H, W)
            mean, log_sd = split_feature(self.cond_split_prior(torch.cat([out, cond], 1)), "cross")
            log_p = gaussian_log_p(z_new, mean, log_sd)
            log_p = log_p.view(b_size, -1).sum(1)

        else:
            indeces = y_onehot.argmax(dim=1)
            mean = torch.stack([getattr(self, f'mean_{i}') for i in range(10)])
            logstd = torch.stack([getattr(self, f'logstd_{i}') for i in range(10)])
            mean = mean[indeces]
            logstd = logstd[indeces]
            log_p = gaussian_log_p(out, mean, logstd)
            log_p = log_p.view(b_size, -1).sum(1)
            z_new = out

        return out, logdet, log_p, z_new

    def reverse(self, output, y_onehot, eps=None):
        input = output

        if self.split:
            H, W = output.shape[2], output.shape[3]
            cond = y_onehot.view(y_onehot.shape[0], 10, 1, 1).expand(-1, -1, H, W)
            mean, log_sd = split_feature(self.cond_split_prior(torch.cat([output, cond], 1)), "cross")
            z = gaussian_sample(eps, mean, log_sd)
            input = torch.cat([output, z], 1)

        else:
            indeces = y_onehot.argmax(dim=1)
            mean = torch.stack([getattr(self, f'mean_{i}') for i in range(10)])
            logstd = torch.stack([getattr(self, f'logstd_{i}') for i in range(10)])
            mean = mean[indeces]
            logstd = logstd[indeces]
            z = gaussian_sample(eps, mean, logstd)
            input = z

        for flow in self.flows[::-1]:
            input = flow.reverse(input, y_onehot)

        b_size, n_channel, height, width = input.shape

        unsqueezed = input.view(b_size, n_channel // 4, 2, 2, height, width)
        unsqueezed = unsqueezed.permute(0, 1, 4, 2, 5, 3)
        unsqueezed = unsqueezed.contiguous().view(
            b_size, n_channel // 4, height * 2, width * 2
        )

        return unsqueezed


class Glow(nn.Module):
    def __init__(
        self, in_channel, n_flow, n_block
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        n_channel = in_channel
        width = 32
        for i in range(n_block - 1):
            self.blocks.append(Block(n_channel, n_flow))
            n_channel *= 2
            width //= 2
        self.blocks.append(Block(n_channel, n_flow, split=False))
          

    def forward(self, input, cond):
        log_p_sum = 0
        logdet = 0
        out = input
        z_outs = []

        for block in self.blocks:
            out, det, log_p, z_new = block(out, cond)
            z_outs.append(z_new)
            logdet = logdet + det

            if log_p is not None:
                log_p_sum = log_p_sum + log_p

        return log_p_sum, logdet, z_outs

    def reverse(self, z_list, cond):
        for i, block in enumerate(self.blocks[::-1]):
            if i == 0:
                input = block.reverse(z_list[-1], cond, z_list[-1])

            else:
                input = block.reverse(input, cond, z_list[-(i + 1)])

        return input

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = {}
parser["batch"]=512
parser["iter"]=default=200000
parser["n_flow"]= 8
parser["n_block"]= 3
parser["affine"]= action=True
parser["n_bits"]= 8
parser["lr"]= 1e-4
parser["img_size"]= 32
parser["n_channels"]= 3
parser["temp"]= 0.7
parser["n_sample"]= 10
parser["path"]=(r"./data")


def sample_data(path, batch_size, image_size):
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.CIFAR10((r"./data"), transform=transform, target_transform=one_hot_encode, download=True)
    loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=4)
    loader = iter(loader)

    while True:
        try:
            yield next(loader)

        except StopIteration:
            loader = DataLoader(
                dataset, shuffle=True, batch_size=batch_size, num_workers=4
            )
            loader = iter(loader)
            yield next(loader)


def one_hot_encode(target):
    """
    One hot encode with fixed 10 classes
    Args: target           - the target labels to one-hot encode
    Retn: one_hot_encoding - the OHE of this tensor
    """
    num_classes = 10
    one_hot_encoding = F.one_hot(torch.tensor(target),num_classes).to(torch.float32)

    return one_hot_encoding


def calc_z_shapes(n_channel, input_size, n_flow, n_block):
    z_shapes = []

    for i in range(n_block - 1):
        input_size //= 2
        n_channel *= 2

        z_shapes.append((n_channel, input_size, input_size))

    input_size //= 2
    z_shapes.append((n_channel * 4, input_size, input_size))

    return z_shapes


def calc_loss(log_p, logdet, image_size, n_bins):
    # log_p = calc_log_p([z_list])
    num_channels = 3
    n_pixel = image_size * image_size * num_channels

    loss = -log(n_bins) * n_pixel
    loss = loss + logdet + log_p

    return (
        (-loss / (log(2) * n_pixel)).mean(),
        (log_p / (log(2) * n_pixel)).mean(),
        (logdet / (log(2) * n_pixel)).mean(),
    )


def train(args, model, optimizer):
    dataset = iter(sample_data(args["path"], args["batch"], args["img_size"]))
    n_bins = 2.0 ** args["n_bits"]

    z_sample = []
    z_shapes = calc_z_shapes(parser["n_channels"], args["img_size"], args["n_flow"], args["n_block"])

    for z in z_shapes:
        z_new = torch.randn(args["n_sample"], *z) * args["temp"]
        z_sample.append(z_new.to(device))

    with tqdm(range(args["iter"])) as pbar:
        for i in pbar:
            best_loss = float('inf')

            image, one_hot_label = next(dataset)
            image = image.to(device)
            one_hot_label = one_hot_label.to(device)
            

            # Preprocess batch
            image = image * 255

            if args["n_bits"] < 8:
                image = torch.floor(image / 2 ** (8 - args["n_bits"]))

            image = image / n_bins - 0.5

            if i == 0:
                with torch.no_grad():
                    log_p, logdet, _ = model(
                        image + torch.rand_like(image) / n_bins,  # Uniform dequantization applied
                        one_hot_label
                    )

                    continue

            else:
                log_p, logdet, _ = model(image + torch.rand_like(image) / n_bins, # Uniform dequantization applied
                                         one_hot_label)

            logdet = logdet.mean()

            loss, log_p, log_det = calc_loss(log_p, logdet, args["img_size"], n_bins)
            model.zero_grad()
            loss.backward()

            # Save loss every 2000 iterations
            if (i+1) % 2000 == 0:
                with open("loss_log_cond_concat_all.txt", "a") as f:
                    f.write(f"Iteration [{i+1}/{200000}], Loss: {loss.item():.4f}\n")


            # warmup_lr = args["lr"] * min(1, i * batch_size / (50000 * 10))
            warmup_lr = args["lr"]
            optimizer.param_groups[0]["lr"] = warmup_lr
            optimizer.step()

            pbar.set_description(
                f"Loss: {loss.item():.5f}; logP: {log_p.item():.5f}; logdet: {log_det.item():.5f}; lr: {warmup_lr:.7f}"
            )
            
            '''if loss < best_loss and ((i+1) % 1 == 0):

                with torch.no_grad():
                    # Get the image tensor and convert it to a NumPy array
                    labels = torch.randint(0, 10, (parser["n_sample"],)).to(device)
                    one_hot_label_sample = F.one_hot(labels, num_classes=10).float()
                    img_tensor = model.reverse(z_sample, one_hot_label_sample).detach().cpu()
                    #print("Output stats: nan?", torch.isnan(img_tensor).any(), "inf?", torch.isinf(img_tensor).any())
                    #exit(0) 
                    img_numpy = img_tensor.numpy()
                    
                    #print(img_numpy)
                    exit(0)                   
                    for j in range(img_numpy.shape[0]):
                        img = img_numpy[j].transpose(1, 2, 0)  # Convert to (H, W, C) format
                        img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)  # Normalize to [0, 255]

                        if img.shape[2] == 1:
                            img = img.squeeze(2)  # (H, W, 1) → (H, W)
    
                        img_pil = Image.fromarray(img)


                        img_pil.save(f"./samples_cond_concat_all/{str(i + 1).zfill(6)}_{j}.png")'''
                
                
            

            if loss < best_loss and ((i+1) % 20000 == 0):
                best_loss = loss
                best_model_state = model.state_dict()
                best_optimizer_state = optimizer.state_dict()
                torch.save(best_model_state, r"./model_cond_concat_all/model_cifar10.pth")
                torch.save(best_optimizer_state, r"./model_cond_concat_all/optimizer_cifar10.pth")



if __name__ == "__main__":
    args = parser
    print(args)

    model_single = Glow(
        args["n_channels"], args["n_flow"], args["n_block"]
    )
    #model = nn.DataParallel(model_single)
    model = model_single
    
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args["lr"])

    train(args, model, optimizer)