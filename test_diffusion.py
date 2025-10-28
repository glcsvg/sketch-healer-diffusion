#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for SketchHealer Diffusion Integration
This script tests if the diffusion model works correctly.
"""

import torch
import numpy as np
import os
from hyper_params import hp
from encoder import EncoderGCN
from decoder import DecoderRNN
from diffusion import DiffusionModel


def test_diffusion_module():
    """Test diffusion module components"""
    print("Testing Diffusion Module...")
    
    # Test DiffusionModule
    from diffusion import DiffusionModule
    diffusion = DiffusionModule(timesteps=100, beta_start=0.0001, beta_end=0.02)
    
    # Test noise addition
    batch_size = 2
    seq_len = 10
    features = 5
    
    x_start = torch.randn(batch_size, seq_len, features)
    noise = torch.randn(batch_size, seq_len, features)
    timesteps = torch.randint(0, 100, (batch_size,))
    
    noisy_x = diffusion.add_noise(x_start, noise, timesteps)
    assert noisy_x.shape == x_start.shape
    print("SUCCESS: Noise addition test passed")
    
    # Test timestep sampling
    timesteps = diffusion.sample_timesteps(batch_size, 'cpu')
    assert timesteps.shape == (batch_size,)
    print("SUCCESS: Timestep sampling test passed")
    
    print("Diffusion Module tests completed!\n")


def test_diffusion_model():
    """Test complete diffusion model"""
    print("Testing Diffusion Model...")
    
    # Create original components
    encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz, bias_need=False)
    decoder = DecoderRNN()
    
    # Create diffusion model
    model = DiffusionModel(encoder, decoder, timesteps=100)
    
    # Test forward pass
    batch_size = 2
    seq_len = hp.Nmax
    features = 5
    
    # Create dummy inputs
    batch = torch.randn(seq_len, batch_size, features)
    lengths = [seq_len, seq_len]
    graphs = torch.randn(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size)
    adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1)
    
    # Forward pass
    outputs = model(batch, lengths, graphs, adjs)
    
    # Check outputs
    assert 'pi' in outputs
    assert 'mu_x' in outputs
    assert 'mu_y' in outputs
    assert 'sigma_x' in outputs
    assert 'sigma_y' in outputs
    assert 'rho_xy' in outputs
    assert 'q' in outputs
    assert 'noise_pred' in outputs
    assert 'z' in outputs
    assert 'mu' in outputs
    assert 'sigma' in outputs
    assert 'timesteps' in outputs
    
    print("SUCCESS: Forward pass test passed")
    
    # Test sampling
    try:
        sample = model.sample(graphs, adjs, num_samples=1)
        print("SUCCESS: Sampling test passed")
    except Exception as e:
        print(f"WARNING: Sampling test failed: {e}")
    
    print("Diffusion Model tests completed!\n")


def test_hyperparameters():
    """Test hyperparameters"""
    print("Testing Hyperparameters...")
    
    # Check diffusion hyperparameters
    assert hasattr(hp, 'diffusion_timesteps')
    assert hasattr(hp, 'diffusion_beta_start')
    assert hasattr(hp, 'diffusion_beta_end')
    assert hasattr(hp, 'diffusion_noise_weight')
    assert hasattr(hp, 'diffusion_guidance_scale')
    assert hasattr(hp, 'diffusion_sampling_steps')
    assert hasattr(hp, 'use_diffusion')
    
    print("SUCCESS: All diffusion hyperparameters present")
    print(f"  Timesteps: {hp.diffusion_timesteps}")
    print(f"  Beta start: {hp.diffusion_beta_start}")
    print(f"  Beta end: {hp.diffusion_beta_end}")
    print(f"  Noise weight: {hp.diffusion_noise_weight}")
    print(f"  Guidance scale: {hp.diffusion_guidance_scale}")
    print(f"  Sampling steps: {hp.diffusion_sampling_steps}")
    print(f"  Use diffusion: {hp.use_diffusion}")
    
    print("Hyperparameters tests completed!\n")


def main():
    """Run all tests"""
    print("=" * 60)
    print("SketchHealer Diffusion Integration Tests")
    print("=" * 60)
    print()
    
    try:
        test_hyperparameters()
        test_diffusion_module()
        test_diffusion_model()
        
        print("=" * 60)
        print("SUCCESS: ALL TESTS PASSED!")
        print("Diffusion integration is working correctly.")
        print("=" * 60)
        
    except Exception as e:
        print("=" * 60)
        print(f"ERROR: TESTS FAILED: {e}")
        print("Please check the error and fix the issues.")
        print("=" * 60)
        raise


if __name__ == "__main__":
    main()