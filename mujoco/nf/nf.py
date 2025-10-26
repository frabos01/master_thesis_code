import torch
import torch.nn as nn
from torch.nn import functional as F
import math

# Torch seed
torch.manual_seed(0)

class AffineCoupling(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, conditional_dim=11):
        super().__init__()
        self.input_dim = input_dim
        self.split_dim = input_dim // 2
        
        # Scale and translate networks
        self.scale_net = nn.Sequential(
            nn.Linear(self.split_dim + conditional_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim - self.split_dim),
            nn.Tanh()  # Keeping scale bounded
        )
        
        self.translate_net = nn.Sequential(
            nn.Linear(self.split_dim + conditional_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim - self.split_dim)
        )

        
        self.scale_net[-2].weight.data.normal_(0, 0.05)  # Last layer is Linear (with Tanh)
        self.scale_net[-2].bias.data.zero_()
        self.translate_net[-1].weight.data.normal_(0, 0.05)  # Last layer is Linear
        self.translate_net[-1].bias.data.zero_()


    def forward(self, x, cond, reverse=False):
        x1, x2 = x[:, :self.split_dim], x[:, self.split_dim:]
        x1_c = torch.cat([x1, cond], dim=1)

        
        if not reverse:
            log_s = self.scale_net(x1_c)
            #s = F.sigmoid(log_s + 2) # Glow
            t = self.translate_net(x1_c)
            x2 = x2 * torch.exp(log_s) + t # RealNVP
            log_det = log_s.sum(dim=1) # # RealNVP
            #x2 = x2 * s + t # Glow
            #log_det = torch.sum(torch.log(s + 1e-6), dim=1) # Glow
        else:
            log_s = self.scale_net(x1_c)
            #s = F.sigmoid(log_s + 2)
            t = self.translate_net(x1_c)
            x2 = (x2 - t) * torch.exp(-log_s) # RealNVP
            log_det = -log_s.sum(dim=1) # RealNVP
            #x2 = (x2 -t) / s # Glow
            #log_det = -torch.sum(torch.log(s + 1e-6), dim=1) # Glow
            
        x = torch.cat([x1, x2], dim=1)
        return x, log_det


class NormalizingFlow(nn.Module):
    def __init__(self, n_flows, input_dim, hidden_dim, conditional_dim):
        super().__init__()
        self.input_dim = input_dim
        self.n_flows = n_flows
        #self.embedding_net = EmbeddingNetwork(conditional_dim, output_dim=256)
        
        # Create flow steps
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(Permute(input_dim))
            self.flows.append(AffineCoupling(input_dim, hidden_dim, conditional_dim))
            
        
        # Base distribution
        #self.base_dist = torch.distributions.Normal(0.0, 1.0)

    def forward(self, x, cond, reverse=False):
        log_det = torch.zeros(x.shape[0], device=x.device)
        #cond = self.embedding_net(cond) # Embedding for conditioner
        
        # a -> z
        if not reverse:
            x = torch.clamp(x, -1.0 + 1e-6, 1.0 - 1e-6)
            log_det += torch.sum(-torch.log(1 - x**2), dim=1)  # Adjust for tanh scaling
            x = torch.atanh(x)  # Apply inverse tanh

            '''x = torch.clamp(x, -0.4 + 1e-6, 0.4 - 1e-6)
            log_det += torch.sum(torch.log(2.5 / (1 - 6.25*(x**2))), dim=1)  # Adjust for tanh scaling
            x = torch.atanh(x/0.4)'''

            for flow in self.flows:
                x, ld = flow(x, cond, reverse)
                log_det += ld
        # z -> a
        else:
            for flow in reversed(self.flows):
                x, ld = flow(x, cond, reverse)
                log_det -= ld

            '''x = 0.4 * torch.tanh(x)  # Apply tanh first
            log_det -= torch.sum(torch.log(0.4 * (1.0 - (x/0.4)**2 + 1e-6)), dim=1)'''

            x = torch.tanh(x)  # Apply tanh first
            log_det -= torch.sum(torch.log(1.0 - x**2 + 1e-6), dim=1)

                
        return x, log_det
    
    def log_prob(self, z, log_det):
        #z, log_det = self.forward(x)
        #log_prob = self.base_dist.log_prob(z).sum(dim=1)
        log_prob_z = -0.5 * torch.sum(z**2, dim=1) - 0.5 * z.shape[1] * torch.log(torch.tensor(2 * torch.pi))
        return log_prob_z + log_det
    
    '''def sample(self, n_samples):
        z = self.base_dist.sample((n_samples,))
        x, _ = self.forward(z, reverse=True)
        return x'''

class Permute(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        perm = torch.randperm(input_dim)
        inv_perm = torch.empty_like(perm).scatter_(
            dim=0, index=perm,
            src=torch.arange(input_dim)
        )
        self.register_buffer('perm', perm)
        self.register_buffer('inv_perm', inv_perm)
    
    def forward(self, x, cond=None, reverse=False):
        if not reverse:
            return x[:, self.perm], torch.zeros(x.shape[0], device=x.device)
        else:
            return x[:, self.inv_perm], torch.zeros(x.shape[0], device=x.device)