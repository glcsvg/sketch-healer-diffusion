#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test generation with existing model
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import PIL
import torch
import torch.nn as nn
from hyper_params import hp
from encoder import EncoderGCN
from decoder import DecoderRNN
from diffusion import DiffusionModel
from utils.sketch_processing import make_graph


def make_image(sequence, epoch, name='_output_'):
    """Create image from sequence"""
    print(f"Creating image for epoch {epoch}, sequence shape: {sequence.shape}")
    
    if len(sequence) == 0:
        print("ERROR: Empty sequence!")
        return
    
    strokes = np.split(sequence, np.where(sequence[:, 2] > 0)[0] + 1)
    print(f"Number of strokes: {len(strokes)}")
    
    fig = plt.figure(figsize=(8, 8))
    ax1 = fig.add_subplot(111)
    ax1.set_xlim(-50, 50)
    ax1.set_ylim(-50, 50)
    ax1.set_aspect('equal')
    
    for i, s in enumerate(strokes):
        if len(s) > 1:
            print(f"Stroke {i}: {len(s)} points")
            plt.plot(s[:, 0], -s[:, 1], 'k-', linewidth=2)
    
    plt.axis('off')
    plt.tight_layout()
    
    # Save image
    filename = f"./model_save/{epoch}{name}.jpg"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close("all")
    print(f"Image saved as: {filename}")


def test_generation_with_model():
    """Test generation with existing model"""
    print("Testing generation with existing model...")
    
    # Load dataset to get Nmax
    from sketch_diffusion import sketch_dataset
    print(f"Dataset loaded, Nmax = {hp.Nmax}")
    
    # Create model
    encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz, bias_need=False)
    decoder = DecoderRNN()
    model = DiffusionModel(encoder, decoder, timesteps=100)
    
    # Load existing model if available
    model_path = "./model_save/diffusion_model_epoch_1000.pth"
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint)
        print("Model loaded successfully!")
    else:
        print("No existing model found, using random initialization")
    
    # Create dummy data
    batch_size = 1
    graphs = torch.randn(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size)
    adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1)
    
    print(f"Graphs shape: {graphs.shape}")
    print(f"Adjs shape: {adjs.shape}")
    
    # Test generation
    model.eval()
    with torch.no_grad():
        z, mu, sigma, final = model.encoder(graphs, adjs)
        print(f"Encoder output z shape: {z.shape}")
        
        # Test decoder
        if z.is_cuda:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda()
        else:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1)
        
        s = sos
        seq_x = []
        seq_y = []
        seq_z = []
        hidden_cell = None
        
        print("Starting generation...")
        print(f"hp.Nmax = {hp.Nmax}")
        print(f"min(20, hp.Nmax) = {min(20, hp.Nmax)}")
        
        for i in range(min(20, hp.Nmax)):  # Limit to 20 steps for testing
            print(f"Loop iteration {i}")
            input_step = torch.cat([s, z.unsqueeze(0)], 2)
            
            # Decode
            pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = model.decoder(
                input_step, z, hidden_cell
            )
            hidden_cell = (hidden, cell)
            
            # Sample next state
            s, dx, dy, pen_down, eos = sample_next_state(pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q)
            
            seq_x.append(dx)
            seq_y.append(dy)
            seq_z.append(pen_down)
            
            print(f"Step {i}: dx={dx:.3f}, dy={dy:.3f}, pen_down={pen_down}, eos={eos}")
            
            if eos:
                print(f"Generation ended at step {i}")
                break
        
        if len(seq_x) > 0:
            # Convert to absolute coordinates
            x_sample = np.cumsum(seq_x, 0)
            y_sample = np.cumsum(seq_y, 0)
            z_sample = np.array(seq_z)
            sequence = np.stack([x_sample, y_sample, z_sample]).T
            
            print(f"Final sequence shape: {sequence.shape}")
            print(f"Sequence data:\n{sequence}")
            
            # Visualize result
            make_image(sequence, 0, name='_test_output_')
        else:
            print("ERROR: No sequence generated!")


def sample_next_state(pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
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
    x, y = sample_bivariate_normal(mu_x_val, mu_y_val, sigma_x_val, sigma_y_val, rho_xy_val)
    
    next_state = torch.zeros(5)
    next_state[0] = x
    next_state[1] = y
    next_state[q_idx + 2] = 1
    
    if pi.is_cuda:
        return next_state.cuda().view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
    else:
        return next_state.view(1, 1, -1), x, y, q_idx == 1, q_idx == 2


def sample_bivariate_normal(mu_x, mu_y, sigma_x, sigma_y, rho_xy, greedy=False):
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


if __name__ == "__main__":
    test_generation_with_model()
