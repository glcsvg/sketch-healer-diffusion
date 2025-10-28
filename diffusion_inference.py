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


def make_image(sequence, name='diffusion_output'):
    """Create image from sequence"""
    strokes = np.split(sequence, np.where(sequence[:, 2] > 0)[0] + 1)
    fig = plt.figure(figsize=(8, 8))
    ax1 = fig.add_subplot(111)
    ax1.set_xlim(-50, 50)
    ax1.set_ylim(-50, 50)
    ax1.set_aspect('equal')
    
    for s in strokes:
        if len(s) > 1:
            plt.plot(s[:, 0], -s[:, 1], 'k-', linewidth=2)
    
    plt.axis('off')
    plt.tight_layout()
    
    # Save image
    filename = f"./output/{name}.jpg"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close("all")
    print(f"Generated image saved as: {filename}")


class DiffusionInference:
    def __init__(self, model_path=None):
        # Create original encoder and decoder
        if hp.use_cuda:
            self.original_encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz,
                                             bias_need=False).cuda()
            self.original_decoder = DecoderRNN().cuda()
        else:
            self.original_encoder = EncoderGCN(hp.graph_number, hp.graph_picture_size, hp.out_f_num, hp.Nz,
                                             bias_need=False)
            self.original_decoder = DecoderRNN()
        
        # Create diffusion model
        self.model = DiffusionModel(
            self.original_encoder, 
            self.original_decoder, 
            timesteps=hp.diffusion_timesteps
        )
        
        if hp.use_cuda:
            self.model = self.model.cuda()
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            print(f"Loaded model from: {model_path}")
        else:
            print("No model loaded. Using random initialization.")
    
    def load_model(self, model_path):
        """Load trained diffusion model"""
        checkpoint = torch.load(model_path, map_location='cuda' if hp.use_cuda else 'cpu')
        self.model.load_state_dict(checkpoint)
        self.model.eval()
    
    def generate_from_noise(self, num_samples=1, guidance_scale=1.0):
        """Generate sketches from pure noise"""
        print(f"Generating {num_samples} sketches from noise...")
        
        self.model.eval()
        with torch.no_grad():
            # Create dummy graphs and adjacency matrices for unconditional generation
            batch_size = num_samples
            
            if hp.use_cuda:
                dummy_graphs = torch.zeros(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size).cuda()
                dummy_adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1).cuda()
            else:
                dummy_graphs = torch.zeros(batch_size, hp.graph_number, 1, hp.graph_picture_size, hp.graph_picture_size)
                dummy_adjs = torch.eye(hp.graph_number).unsqueeze(0).repeat(batch_size, 1, 1)
            
            # Generate sequences
            generated_sequences = []
            for i in range(num_samples):
                sequence = self._sample_sequence(dummy_graphs[i:i+1], dummy_adjs[i:i+1], guidance_scale)
                generated_sequences.append(sequence)
                
                # Visualize
                make_image(sequence, f"noise_generated_{i}")
        
        return generated_sequences
    
    def generate_from_sketch(self, sketch_data, num_samples=1, guidance_scale=1.0):
        """Generate sketches conditioned on input sketch"""
        print(f"Generating {num_samples} sketches conditioned on input...")
        
        self.model.eval()
        with torch.no_grad():
            # Process input sketch
            graph_tensor, adj_matrix = make_graph(
                sketch_data, 
                graph_num=hp.graph_number,
                graph_picture_size=hp.graph_picture_size, 
                mask_prob=0.0
            )
            
            if hp.use_cuda:
                graphs = graph_tensor.unsqueeze(0).cuda()
                adjs = adj_matrix.unsqueeze(0).cuda()
            else:
                graphs = graph_tensor.unsqueeze(0)
                adjs = adj_matrix.unsqueeze(0)
            
            # Generate sequences
            generated_sequences = []
            for i in range(num_samples):
                sequence = self._sample_sequence(graphs, adjs, guidance_scale)
                generated_sequences.append(sequence)
                
                # Visualize
                make_image(sequence, f"conditioned_generated_{i}")
        
        return generated_sequences
    
    def _sample_sequence(self, graphs, adjs, guidance_scale=1.0):
        """Sample a single sequence using diffusion process"""
        device = graphs.device
        batch_size = graphs.size(0)
        
        # Start with pure noise in latent space
        z = torch.randn(batch_size, hp.Nz, device=device)
        
        # Denoise step by step (simplified version)
        sampling_steps = min(hp.diffusion_sampling_steps, hp.diffusion_timesteps)
        step_size = hp.diffusion_timesteps // sampling_steps
        
        for step in range(sampling_steps):
            t = hp.diffusion_timesteps - 1 - step * step_size
            timesteps = torch.full((batch_size,), t, device=device)
            
            # Get model prediction
            with torch.no_grad():
                # Encode with timestep
                z_pred, mu, sigma, final = self.model.encoder(graphs, adjs, timesteps)
                
                # Apply guidance if scale > 1
                if guidance_scale > 1.0:
                    # Unconditional prediction
                    z_uncond, _, _, _ = self.model.encoder(graphs, adjs, timesteps)
                    # Guided prediction
                    z = z_uncond + guidance_scale * (z_pred - z_uncond)
                else:
                    z = z_pred
        
        # Generate sequence from final latent
        sequence = self._decode_sequence(z, graphs, adjs)
        return sequence
    
    def _decode_sequence(self, z, graphs, adjs):
        """Decode latent representation to sequence"""
        batch_size = z.size(0)

        # Create start of sequence
        if hp.use_cuda:
            sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).cuda().unsqueeze(0)
        else:
            sos = torch.stack([torch.Tensor([0, 0, 1, 0, 0])] * batch_size).unsqueeze(0)

        s = sos
        hidden_cell = None
        sequence_points = []

        for i in range(hp.Nmax):
            input_step = torch.cat([s, z.unsqueeze(0)], 2)

            # Decode
            pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = self.model.decoder(
                input_step, z, hidden_cell
            )
            hidden_cell = (hidden, cell)

            # Sample next state
            sample = self._sample_next_state(pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q)

            # Eğer _sample_next_state düzgün tuple döndürmezse fallback
            if sample is None or len(sample) != 5:
                s, dx, dy, pen_down, eos = torch.zeros_like(s), 0.0, 0.0, 0.0, True
            else:
                s, dx, dy, pen_down, eos = sample

            # dx, dy, pen_down değerlerini float olarak al
            dx = float(dx)
            dy = float(dy)
            pen = 1.0 if pen_down else 0.0

            # Listeye ekle
            sequence_points.append([dx, dy, pen])

            if eos:
                break

        # Eğer liste boşsa fallback bir nokta ekle
        if len(sequence_points) == 0:
            sequence_points.append([0.0, 0.0, 1.0])

        # NumPy array'e dönüştür
        sequence = np.array(sequence_points, dtype=np.float32)

        # Absolute koordinatlara çevir
        x_coords = np.cumsum(sequence[:, 0])
        y_coords = np.cumsum(sequence[:, 1])
        pen_states = sequence[:, 2]

        final_sequence = np.column_stack([x_coords, y_coords, pen_states])
        return final_sequence

    
    def _sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        # Mixture index
        pi_np = pi.data[0, 0, :].cpu().numpy()
        pi_np = np.clip(pi_np, 1e-5, 1.0)
        pi_np /= pi_np.sum()
        pi_idx = np.random.choice(len(pi_np), p=pi_np)

        # Pen state
        q_np = q.data[0, 0, :].cpu().numpy()
        q_np = np.clip(q_np, 1e-5, 1.0)
        q_np /= q_np.sum()
        q_idx = np.random.choice(len(q_np), p=q_np)

        mu_x_val = mu_x.data[0, 0, pi_idx].item()
        mu_y_val = mu_y.data[0, 0, pi_idx].item()
        sigma_x_val = max(sigma_x.data[0,0,pi_idx].item(), 1e-2)
        sigma_y_val = max(sigma_y.data[0,0,pi_idx].item(), 1e-2)

        rho_xy_val = rho_xy.data[0, 0, pi_idx].item()

        x, y = self._sample_bivariate_normal(mu_x_val, mu_y_val, sigma_x_val, sigma_y_val, rho_xy_val)

        # Pen state logic
        pen_down = (q_idx == 0)       # çizim
        pen_up = (q_idx == 1)         # kalemi kaldır
        eos = (q_idx == 2)            # sequence bitiş

        next_state = torch.zeros(5)
        next_state[0] = x
        next_state[1] = y
        next_state[2] = 1 if pen_down else 0
        next_state[3] = 1 if not pen_down and not eos else 0
        next_state[4] = 1 if eos else 0

        if hp.use_cuda:
            return next_state.cuda().view(1, 1, -1), x, y, pen_down, eos
        else:
            return next_state.view(1, 1, -1), x, y, pen_down, eos

    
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


def load_sample_sketch():
    """Load a sample sketch for conditioning"""
    try:
        # Try to load from dataset
        dataset_path = hp.data_location
        category = hp.category[0]  # Use first category
        
        dataset = np.load(os.path.join(dataset_path, category), encoding='latin1', allow_pickle=True)
        sketches = dataset['test']
        
        # Return a random sketch
        idx = np.random.randint(0, len(sketches))
        return sketches[idx]
    except:
        # Return a simple dummy sketch if dataset not available
        dummy_sketch = np.array([
            [0, 0, 0],
            [10, 0, 0],
            [0, 10, 1],
            [10, 10, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        return dummy_sketch


if __name__ == "__main__":
    # Create inference object
    model_path = "./model_save_bus/diffusion_model_epoch_26000.pth"  # Adjust path as needed
    inference = DiffusionInference(model_path)
    
    print("Diffusion Sketch Generation")
    print("=" * 50)
    
    # Generate from noise
    print("\n1. Generating sketches from noise...")
    noise_samples = inference.generate_from_noise(num_samples=3, guidance_scale=1.0)
    
    # Generate conditioned on input sketch
    print("\n2. Generating sketches conditioned on input...")
    sample_sketch = load_sample_sketch()
    conditioned_samples = inference.generate_from_sketch(
        sample_sketch, 
        num_samples=3, 
        guidance_scale=1.5
    )
    
    print("\nGeneration complete! Check ./model_save/ for output images.")

