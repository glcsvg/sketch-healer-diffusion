#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple test for diffusion decoder
"""

import torch
import numpy as np
from hyper_params import hp
from encoder import EncoderGCN
from decoder import DecoderRNN
from diffusion import DiffusionDecoder


def test_diffusion_decoder():
    """Test diffusion decoder"""
    print("Testing diffusion decoder...")
    
    # Create models
    encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz, bias_need=False)
    original_decoder = DecoderRNN()
    diffusion_decoder = DiffusionDecoder(original_decoder)
    
    # Create dummy data
    batch_size = 1
    graphs = torch.randn(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size)
    adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1)
    
    # Test encoder
    encoder.eval()
    diffusion_decoder.eval()
    
    with torch.no_grad():
        z, mu, sigma, final = encoder(graphs, adjs)
        print(f"Encoder output z shape: {z.shape}")
        
        # Test decoder with single step
        if z.is_cuda:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda()
        else:
            sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1)
        
        input_step = torch.cat([sos, z.unsqueeze(0)], 2)
        print(f"Input step shape: {input_step.shape}")
        
        try:
            pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = diffusion_decoder(input_step, z, None)
            print(f"Diffusion decoder outputs:")
            print(f"  pi shape: {pi.shape}")
            print(f"  mu_x shape: {mu_x.shape}")
            print(f"  q shape: {q.shape}")
            print(f"  pi values: {pi.data[0, 0, :5]}")
            print(f"  q values: {q.data[0, 0, :]}")
            print("SUCCESS: Diffusion decoder works!")
            
        except Exception as e:
            print(f"ERROR in diffusion decoder: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    test_diffusion_decoder()

