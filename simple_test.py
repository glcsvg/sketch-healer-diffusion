#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Very simple test
"""

import torch
import numpy as np
from hyper_params import hp
from encoder import EncoderGCN
from decoder import DecoderRNN
from diffusion import DiffusionModel


def simple_test():
    """Very simple test"""
    print("Simple test...")
    
    # Create model
    encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz, bias_need=False)
    decoder = DecoderRNN()
    model = DiffusionModel(encoder, decoder, timesteps=100)
    
    # Create dummy data
    batch_size = 1
    graphs = torch.randn(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size)
    adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1)
    
    print(f"Graphs shape: {graphs.shape}")
    print(f"Adjs shape: {adjs.shape}")
    
    # Test encoder
    model.eval()
    with torch.no_grad():
        z, mu, sigma, final = model.encoder(graphs, adjs)
        print(f"Encoder output z shape: {z.shape}")
        
        # Test single step
        if z.is_cuda:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda()
        else:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1)
        
        input_step = torch.cat([sos, z.unsqueeze(0)], 2)
        print(f"Input step shape: {input_step.shape}")
        
        # Decode
        pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = model.decoder(input_step, z, None)
        print(f"Decoder outputs:")
        print(f"  pi shape: {pi.shape}")
        print(f"  q shape: {q.shape}")
        print(f"  pi values: {pi.data[0, 0, :5]}")
        print(f"  q values: {q.data[0, 0, :]}")
        
        # Test sampling
        print("Testing sampling...")
        pi_np = pi.data[0, 0, :].cpu().numpy()
        print(f"pi_np shape: {pi_np.shape}")
        print(f"pi_np values: {pi_np[:5]}")
        
        # Simple sampling
        pi_idx = np.random.choice(hp.M, p=pi_np)
        print(f"Selected pi_idx: {pi_idx}")
        
        q_np = q.data[0, 0, :].cpu().numpy()
        q_idx = np.random.choice(3, p=q_np)
        print(f"Selected q_idx: {q_idx}")
        
        print("SUCCESS: Basic test passed!")


if __name__ == "__main__":
    simple_test()

