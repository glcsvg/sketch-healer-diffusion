import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from hyper_params import hp


class DiffusionModule(nn.Module):
    """
    Diffusion module for sketch generation with timestep conditioning
    """
    def __init__(self, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        super(DiffusionModule, self).__init__()
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        # Create noise schedule
        self.betas = self._create_beta_schedule()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Calculate diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculate posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
    def _create_beta_schedule(self):
        """Create beta schedule for diffusion process"""
        return torch.linspace(self.beta_start, self.beta_end, self.timesteps)
    
    def add_noise(self, x_start, noise, timesteps):
        """
        Add noise to clean data according to diffusion process
        Args:
            x_start: Clean data (batch_size, seq_len, features)
            noise: Random noise to add
            timesteps: Timestep indices
        Returns:
            Noisy data
        """
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[timesteps].reshape(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[timesteps].reshape(-1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def sample_timesteps(self, batch_size, device):
        """Sample random timesteps for training"""
        return torch.randint(0, self.timesteps, (batch_size,), device=device)
    
    def sample_noise(self, shape, device):
        """Sample random noise"""
        return torch.randn(shape, device=device)


class TimestepEmbedding(nn.Module):
    """
    Timestep embedding for conditioning neural networks
    """
    def __init__(self, dim):
        super(TimestepEmbedding, self).__init__()
        self.dim = dim
        
    def forward(self, timesteps):
        """
        Create sinusoidal timestep embeddings
        Args:
            timesteps: Tensor of timestep indices
        Returns:
            Timestep embeddings
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class DiffusionEncoder(nn.Module):
    """
    Modified encoder that incorporates timestep conditioning
    """
    def __init__(self, original_encoder, timestep_dim=128):
        super(DiffusionEncoder, self).__init__()
        self.original_encoder = original_encoder
        self.timestep_embedding = TimestepEmbedding(timestep_dim)
        self.timestep_proj = nn.Linear(timestep_dim, hp.Nz)
        
    def forward(self, input_imgs, adj_matrix, timesteps=None):
        """
        Forward pass with optional timestep conditioning
        Args:
            input_imgs: Input images
            adj_matrix: Adjacency matrix
            timesteps: Optional timestep conditioning
        Returns:
            z, mu, sigma, final_features
        """
        # Get original encoder output
        z, mu, sigma, final = self.original_encoder(input_imgs, adj_matrix)
        
        # Add timestep conditioning if provided
        if timesteps is not None:
            t_emb = self.timestep_embedding(timesteps)
            t_proj = self.timestep_proj(t_emb)
            
            # Modify mu and sigma with timestep information
            mu = mu + t_proj
            sigma = sigma + t_proj
            
            # Re-sample z with modified parameters
            sigma_e = torch.exp(sigma / 2.)
            z_size = mu.size()
            if mu.get_device() != -1:
                n = torch.normal(torch.zeros(z_size), torch.ones(z_size)).cuda(mu.get_device())
            else:
                n = torch.normal(torch.zeros(z_size), torch.ones(z_size))
            z = mu + sigma_e * n
        
        return z, mu, sigma, final


class DiffusionDecoder(nn.Module):
    """
    Modified decoder that can handle noisy inputs and timestep conditioning
    """
    def __init__(self, original_decoder, timestep_dim=128):
        super(DiffusionDecoder, self).__init__()
        self.original_decoder = original_decoder
        self.timestep_embedding = TimestepEmbedding(timestep_dim)
        self.timestep_proj = nn.Linear(timestep_dim, hp.Nz)  # Project to latent dimension
        
    def forward(self, inputs, z, hidden_cell=None, timesteps=None):
        """
        Forward pass with timestep conditioning
        Args:
            inputs: Input sequence
            z: Latent representation
            hidden_cell: LSTM hidden state
            timesteps: Optional timestep conditioning
        Returns:
            Decoder outputs
        """
        # Add timestep conditioning to z if provided
        if timesteps is not None:
            t_emb = self.timestep_embedding(timesteps)
            t_proj = self.timestep_proj(t_emb)
            
            # Modify z with timestep information
            z = z + t_proj
        
        # Use original decoder
        return self.original_decoder(inputs, z, hidden_cell)


class DiffusionModel(nn.Module):
    """
    Complete diffusion model integrating encoder and decoder
    """
    def __init__(self, original_encoder, original_decoder, timesteps=1000):
        super(DiffusionModel, self).__init__()
        self.timesteps = timesteps
        
        # Create diffusion components
        self.diffusion = DiffusionModule(timesteps)
        self.encoder = DiffusionEncoder(original_encoder)
        self.decoder = DiffusionDecoder(original_decoder)
        
        # Noise prediction head
        self.noise_predictor = nn.Sequential(
            nn.Linear(hp.dec_hidden_size, hp.dec_hidden_size),
            nn.ReLU(),
            nn.Linear(hp.dec_hidden_size, hp.Nz)
        )
        
    def forward(self, batch, lengths, graphs, adjs, timesteps=None):
        """
        Forward pass for diffusion training
        Args:
            batch: Input batch
            lengths: Sequence lengths
            graphs: Graph representations
            adjs: Adjacency matrices
            timesteps: Optional timesteps (if None, sample randomly)
        Returns:
            Predicted noise and other outputs
        """
        batch_size = batch.size(1)
        device = batch.device
        
        # Sample timesteps if not provided
        if timesteps is None:
            timesteps = self.diffusion.sample_timesteps(batch_size, device)
        
        # Encode to get latent representation
        z, mu, sigma, final = self.encoder(graphs, adjs, timesteps)
        
        # Create start of sequence
        if batch.is_cuda:
            sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).cuda().unsqueeze(0)
        else:
            sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).unsqueeze(0)
        
        batch_init = torch.cat([sos, batch], 0)
        z_stack = torch.stack([z] * (hp.Nmax + 1))
        inputs = torch.cat([batch_init, z_stack], 2)
        
        # Decode with timestep conditioning
        pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = self.decoder(inputs, z, None, timesteps)
        
        # Predict noise from hidden states
        noise_pred = self.noise_predictor(hidden.view(-1, hp.dec_hidden_size))
        
        return {
            'pi': pi,
            'mu_x': mu_x,
            'mu_y': mu_y,
            'sigma_x': sigma_x,
            'sigma_y': sigma_y,
            'rho_xy': rho_xy,
            'q': q,
            'noise_pred': noise_pred,
            'z': z,
            'mu': mu,
            'sigma': sigma,
            'timesteps': timesteps
        }
    
    def sample(self, graphs, adjs, num_samples=1, guidance_scale=1.0):
        """
        Sample from the diffusion model
        Args:
            graphs: Input graphs
            adjs: Adjacency matrices
            num_samples: Number of samples to generate
            guidance_scale: Guidance scale for sampling
        Returns:
            Generated sequences
        """
        device = graphs.device
        batch_size = graphs.size(0)
        
        # Start with pure noise
        z = torch.randn(batch_size, hp.Nz, device=device)
        
        # Denoise step by step
        for t in reversed(range(self.timesteps)):
            timesteps = torch.full((batch_size,), t, device=device)
            
            # Encode with timestep
            z, mu, sigma, final = self.encoder(graphs, adjs, timesteps)
            
            # Create start of sequence
            if graphs.is_cuda:
                sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).cuda().unsqueeze(0)
            else:
                sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).unsqueeze(0)
            
            # Generate sequence step by step
            s = sos
            hidden_cell = None
            
            for i in range(hp.Nmax):
                input_step = torch.cat([s, z.unsqueeze(0)], 2)
                pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = self.decoder(
                    input_step, z, hidden_cell, timesteps
                )
                hidden_cell = (hidden, cell)
                
                # Sample next state
                s, dx, dy, pen_down, eos = self._sample_next_state(pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q)
                
                if eos:
                    break
        
        return s
    
    def _sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        """Sample next state from mixture parameters"""
        def adjust_temp(pi_pdf):
            pi_pdf = torch.log(1e-3 + torch.abs(pi_pdf)) / hp.temperature
            pi_pdf = torch.exp(pi_pdf)
            pi_pdf = pi_pdf / pi_pdf.sum()
            return pi_pdf
        
        # Get mixture index
        pi_np = pi.data[0, 0, :].cpu().numpy()
        pi_np = adjust_temp(torch.tensor(pi_np)).numpy()
        pi_idx = np.random.choice(hp.M, p=pi_np)
        
        # Get pen state
        q_np = q.data[0, 0, :].cpu().numpy()
        q_np = adjust_temp(torch.tensor(q_np)).numpy()
        q_idx = np.random.choice(3, p=q_np)
        
        # Get mixture params
        mu_x_val = mu_x.data[0, 0, pi_idx]
        mu_y_val = mu_y.data[0, 0, pi_idx]
        sigma_x_val = sigma_x.data[0, 0, pi_idx]
        sigma_y_val = sigma_y.data[0, 0, pi_idx]
        rho_xy_val = rho_xy.data[0, 0, pi_idx]
        
        # Sample from bivariate normal
        x, y = self._sample_bivariate_normal(mu_x_val, mu_y_val, sigma_x_val, sigma_y_val, rho_xy_val)
        
        next_state = torch.zeros(5)
        next_state[0] = x
        next_state[1] = y
        next_state[q_idx + 2] = 1
        
        if hp.use_cuda:
            return next_state.cuda().view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
        else:
            return next_state.view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
    
    def _sample_bivariate_normal(self, mu_x, mu_y, sigma_x, sigma_y, rho_xy, greedy=False):
        """Sample from bivariate normal distribution"""
        mu_x = mu_x.item()
        mu_y = mu_y.item()
        sigma_x = sigma_x.item()
        sigma_y = sigma_y.item()
        rho_xy = rho_xy.item()
        
        if greedy:
            return mu_x, mu_y
        
        mean = [mu_x, mu_y]
        sigma_x *= np.sqrt(hp.temperature)
        sigma_y *= np.sqrt(hp.temperature)
        
        cov = [[sigma_x * sigma_x, rho_xy * sigma_x * sigma_y],
               [rho_xy * sigma_x * sigma_y, sigma_y * sigma_y]]
        x = np.random.multivariate_normal(mean, cov, 1)
        return x[0][0], x[0][1]
