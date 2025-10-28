# SketchHealer Diffusion Integration 



### 1. `diffusion.py` - Ana Diffusion Module
- **DiffusionModule**: Noise scheduling ve denoising işlemleri
- **TimestepEmbedding**: Sinusoidal timestep embeddings
- **DiffusionEncoder**: Timestep conditioning ile encoder
- **DiffusionDecoder**: Timestep conditioning ile decoder  
- **DiffusionModel**: Tam entegre diffusion model

### 2. `sketch_diffusion.py` - Diffusion Training
- **DiffusionSketchModel**: Ana training class
- Combined loss (reconstruction + diffusion)
- Timestep-aware training
- Gradient clipping ve learning rate decay

### 3. `diffusion_inference.py` - Diffusion Inference
- **DiffusionInference**: Generation class
- Noise'dan unconditional generation
- Input sketch'e göre conditional generation
- Guidance scale ile kontrol



## Hypers parameters

### `hyper_params.py`
Yeni diffusion parametreleri eklendi:
```python
self.diffusion_timesteps = 1000
self.diffusion_beta_start = 0.0001
self.diffusion_beta_end = 0.02
self.diffusion_noise_weight = 1.0
self.diffusion_guidance_scale = 1.0
self.diffusion_sampling_steps = 100
self.use_diffusion = True
```

## Kullanım

### Training
```bash
python3 sketch_diffusion.py
```

### Inference
```bash
python3 diffusion_inference.py
```

### Test
```bash
python3 test_diffusion.py
```

## Ana Özellikler

### 1. Diffusion Process
- **Forward Process**: Clean data'ya noise ekleme
- **Reverse Process**: Noise'dan clean data'ya dönüşüm
- **Timestep Conditioning**: Her timestep için özel conditioning

### 2. Training Loss
```
Total Loss = Reconstruction Loss + λ × Diffusion Loss
```

### 3. Sampling Methods
- **Unconditional**: Pure noise'dan generation
- **Conditional**: Input sketch'e göre generation
- **Guidance Scale**: Generation kalitesini kontrol etme



