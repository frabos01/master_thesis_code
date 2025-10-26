import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List

class ConditionalNeuralSplineFlow(nn.Module):
    def __init__(self, conditioner_dim: int = 6, num_bins: int = 8, bound: float = 1.0, num_layers: int = 5):
        """
        Conditional Neural Spline Flow with Rational Quadratic Splines
        
        Args:
            conditioner_dim: Dimension of conditioner vector
            num_bins: Number of bins (K)
            bound: Bound for input domain [-bound, bound]
            num_layers: Number of spline flow layers
        """
        super().__init__()
        self.num_bins = num_bins
        self.bound = bound
        self.num_layers = num_layers
        
        # Create multiple spline layers
        self.spline_layers = nn.ModuleList([
            self._create_spline_layer(conditioner_dim) for _ in range(num_layers)
        ])
    
    def _create_spline_layer(self, conditioner_dim: int) -> nn.Module:
        """Create a single spline layer"""
        return nn.Sequential(
            nn.Linear(conditioner_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_bins * 2 + (self.num_bins - 1))
        )
    
    def _compute_spline_params(self, conditioner: torch.Tensor, layer_idx: int) -> Tuple:
        """
        Compute spline parameters from conditioner vector for a specific layer
        
        Returns:
            widths: x-coordinates of knots (B, K+1)
            heights: y-coordinates of knots (B, K+1)  
            derivatives: derivatives at inner knots (B, K+1) with boundaries = 1
        """
        batch_size = conditioner.shape[0]
        eps = 1e-3  # min bin width/height/derivative
        
        # Get raw parameters from network
        raw_params = self.spline_layers[layer_idx](conditioner)  # (B, 2*K + (K-1))
        
        # Split into widths, heights, and derivatives
        widths_raw = raw_params[:, :self.num_bins]
        heights_raw = raw_params[:, self.num_bins:2*self.num_bins]
        derivatives_raw = raw_params[:, 2*self.num_bins:]
        
        # Apply constraints to ensure monotonicity
        # Widths: positive and sum to 1 (will be scaled to [-bound, bound] range)
        widths_normalized = F.softmax(widths_raw, dim=-1)
        widths = eps + (1 - self.num_bins * eps) * widths_normalized
        
        # Heights: positive and sum to 1 (will be scaled to [-bound, bound] range)
        heights_normalized = F.softmax(heights_raw, dim=-1)
        heights = eps + (1 - self.num_bins * eps) * heights_normalized
        
        # Derivatives: positive for inner knots, 1 for boundary knots
        derivatives = F.softplus(derivatives_raw) + eps
        
        # Create knot positions with exact boundaries using cumulative sums
        # Width knots: [-bound, ..., bound]
        cumulative_widths = torch.cumsum(widths, dim=-1)
        # Scale cumulative sums from [0, 1] to [-bound, bound]
        widths_knots = (2 * self.bound) * torch.cat([
            torch.zeros((batch_size, 1), device=conditioner.device),
            cumulative_widths
        ], dim=-1) - self.bound
        # Force exact boundaries
        widths_knots[:, 0] = -self.bound
        widths_knots[:, -1] = self.bound
        
        # Height knots: [-bound, ..., bound]
        cumulative_heights = torch.cumsum(heights, dim=-1)
        # Scale cumulative sums from [0, 1] to [-bound, bound]
        heights_knots = (2 * self.bound) * torch.cat([
            torch.zeros((batch_size, 1), device=conditioner.device),
            cumulative_heights
        ], dim=-1) - self.bound
        # Force exact boundaries
        heights_knots[:, 0] = -self.bound
        heights_knots[:, -1] = self.bound
        
        # Derivatives: add boundary derivatives (set to 1 as per paper)
        derivatives_full = torch.cat([
            torch.ones((batch_size, 1), device=conditioner.device),
            derivatives,
            torch.ones((batch_size, 1), device=conditioner.device)
        ], dim=-1)
        
        return widths_knots, heights_knots, derivatives_full
    
    def _rqs_forward_layer(self, x: torch.Tensor,
                       widths: torch.Tensor,
                       heights: torch.Tensor,
                       derivatives: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One RQS layer forward: x -> y, with identity outside [-bound, bound].
        Shapes:
        x: (B, 1)
        widths/heights/derivatives: (B, K+1)
        Returns:
        y: (B, 1)
        logdet: (B, 1)
        """
        B = x.shape[0]
        K = self.num_bins
        eps = 1e-3

        # mask for active spline region
        inside = (x >= -self.bound) & (x <= self.bound)

        # For bin search, clamp to valid range; we’ll restore identity with the mask later.
        #x_clamped = x.clamp(-self.bound, self.bound)

        # bin indices (B, 1)
        bin_idx = torch.searchsorted(widths, x, right=False) - 1
        bin_idx = bin_idx.clamp(0, K - 1)

        # gather helper
        def g(t, i):
            return torch.gather(t, 1, i)

        x_k  = g(widths,      bin_idx)
        x_k1 = g(widths,      bin_idx + 1)
        y_k  = g(heights,     bin_idx)
        y_k1 = g(heights,     bin_idx + 1)
        d_k  = g(derivatives, bin_idx)
        d_k1 = g(derivatives, bin_idx + 1)

        # normalized position ξ in the bin (B, 1)
        denom_x = (x_k1 - x_k).clamp_min(eps)
        xi = ((x - x_k) / denom_x).clamp(0.0, 1.0)

        # slope s_k (B, 1)
        s_k = (y_k1 - y_k) / denom_x

        # rational quadratic forward mapping
        num = s_k * xi.pow(2) + d_k * xi * (1.0 - xi)
        den = s_k + (d_k1 + d_k - 2.0 * s_k) * xi * (1.0 - xi)
        y_inside = y_k + (y_k1 - y_k) * (num / den.clamp_min(eps))

        # log |dy/dx| inside
        log_num = torch.log(
            (s_k.pow(2) * (d_k1 * xi.pow(2) + 2.0 * s_k * xi * (1.0 - xi) + d_k * (1.0 - xi).pow(2))).clamp_min(eps)
        )
        log_den = 2.0 * torch.log(den.clamp_min(eps))
        log_bin = torch.log(denom_x.clamp_min(eps))
        logdet_inside = (log_num - log_den - log_bin)

        # compose with identity outside
        y = torch.where(inside, y_inside, x)
        logdet = torch.where(inside, logdet_inside, torch.zeros_like(x))

        return y, logdet


    def _rqs_inverse_layer(self, y: torch.Tensor,
                        widths: torch.Tensor,
                        heights: torch.Tensor,
                        derivatives: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One RQS layer inverse: y -> x, with identity outside [-bound, bound].
        Shapes:
        y: (B, 1)
        widths/heights/derivatives: (B, K+1)
        Returns:
        x: (B, 1)
        logdet: (B, 1)  (log |dx/dy|)
        """
        B = y.shape[0]
        K = self.num_bins
        eps = 1e-3

        inside = (y >= -self.bound) & (y <= self.bound)
        #y_clamped = y.clamp(-self.bound, self.bound)

        # find bin in y-space
        bin_idx = torch.searchsorted(heights, y, right=False) - 1
        bin_idx = bin_idx.clamp(0, K - 1)

        def g(t, i):
            return torch.gather(t, 1, i)

        x_k  = g(widths, bin_idx)
        x_k1 = g(widths, bin_idx + 1)
        y_k  = g(heights, bin_idx)
        y_k1 = g(heights, bin_idx + 1)
        d_k  = g(derivatives, bin_idx)
        d_k1 = g(derivatives, bin_idx + 1)

        denom_x = (x_k1 - x_k).clamp_min(eps)
        s_k = (y_k1 - y_k) / denom_x

        # Solve quadratic for ξ from y (Durkan et al. 2019)
        A = (y_k1 - y_k) * (s_k - d_k) + (y - y_k) * (d_k1 + d_k - 2.0 * s_k)
        Bc = (y_k1 - y_k) * d_k - (y - y_k) * (d_k1 + d_k - 2.0 * s_k)
        C = -s_k * (y - y_k)

        disc = (Bc.pow(2) - 4.0 * A * C).clamp_min(eps)
        xi = 2.0 * C / (-Bc - torch.sqrt(disc))
        xi = xi.clamp(0.0, 1.0)

        x_inside = x_k + xi * denom_x

        # log |dx/dy| = - log |dy/dx| from forward
        den = s_k + (d_k1 + d_k - 2.0 * s_k) * xi * (1.0 - xi)
        num = s_k.pow(2) * (d_k1 * xi.pow(2) + 2.0 * s_k * xi * (1.0 - xi) + d_k * (1.0 - xi).pow(2))
        logdet_inside = -(torch.log(num.clamp_min(eps)) - 2.0 * torch.log(den.clamp_min(eps)) - torch.log(denom_x.clamp_min(eps)))

        x = torch.where(inside, x_inside, y)
        logdet = torch.where(inside, logdet_inside, torch.zeros_like(y))

        if torch.isnan(x).any():
            print("NaN in INVERSE")
            print(s_k.shape)
            print(y_k.shape)
            exit(0)

        return x, logdet
    
    def forward(self, x: torch.Tensor, conditioner: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 1) assumed in (-1, 1) due to atanh pre-step below.
        Returns:
        z: (B, 1)
        total_log_det: (B, 1) = log |∂z/∂x|
        """
        assert x.dim() == 2 and x.size(1) == 1, "x must be (B, 1)"
        assert conditioner.dim() == 2, "conditioner must be (B, C)"

        # atanh pre-squash: u = atanh(x)
        x_clamped = x.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        total_log_det = -torch.log(1.0 - x_clamped.pow(2) + 1e-8)  # d(atanh)/dx = 1/(1-x^2)
        z = torch.atanh(x_clamped)  # (B, 1)

        # apply L spline layers
        for layer_idx in range(self.num_layers):
            widths, heights, derivatives = self._compute_spline_params(conditioner, layer_idx)  # (B, K+1)
            z, ld = self._rqs_forward_layer(z, widths, heights, derivatives)  # each (B, 1)
            total_log_det = total_log_det + ld

        return z, total_log_det
    
    def inverse(self, z: torch.Tensor, conditioner: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z: (B, 1)
        Returns:
        x: (B, 1)
        total_log_det: (B, 1) = log |∂x/∂z|
        """
        assert z.dim() == 2 and z.size(1) == 1, "z must be (B, 1)"
        assert conditioner.dim() == 2, "conditioner must be (B, C)"

        x = z
        total_log_det = torch.zeros_like(z)

        # invert layers in reverse order
        for layer_idx in reversed(range(self.num_layers)):
            widths, heights, derivatives = self._compute_spline_params(conditioner, layer_idx)
            x, ld = self._rqs_inverse_layer(x, widths, heights, derivatives)
            total_log_det = total_log_det + ld  # accumulating log |dx/d(current)|

        # final tanh: x = tanh(u)
        x_out = torch.tanh(x)
        # NOTE: In inverse we need log |dx/du| = log(1 - x^2)
        total_log_det = total_log_det + torch.log(1.0 - x_out.pow(2) + 1e-8)

        return x_out, total_log_det

    
    def log_prob(self, x: torch.Tensor, conditioner: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of x under the flow
        """
        # Transform x to z and get total log determinant
        z, total_log_det = self.forward(x, conditioner)
        
        # Base distribution: standard normal
        log_pz = -0.5 * (z.pow(2) + torch.log(torch.tensor(2 * np.pi, device=z.device)))
        
        # Change of variables: log p(x) = log p(z) + sum(log |det J|)
        log_prob = log_pz + total_log_det
        
        return log_prob