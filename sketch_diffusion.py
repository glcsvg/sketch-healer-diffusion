import os
import numpy as np
import matplotlib.pyplot as plt
import PIL
import torch
import torch.nn as nn
from torch import optim
from hyper_params import hp
from encoder import EncoderGCN
from decoder import DecoderRNN
from diffusion import DiffusionModel
from utils.sketch_processing import make_graph


################################# load and prepare data
class SketchesDataset:
    def __init__(self, path: str, category: list, mode="train"):
        self.sketches = None
        self.sketches_normed = None
        self.max_sketches_len = 0
        self.path = path
        self.category = category
        self.mode = mode

        tmp_sketches = []
        for c in self.category:
            dataset = np.load(os.path.join(self.path, c), encoding='latin1', allow_pickle=True)
            tmp_sketches.append(dataset[self.mode])
            print(f"dataset: {c} added.")
        data_sketches = np.concatenate(tmp_sketches)
        print(f"length of trainset: {len(data_sketches)}")

        data_sketches = self.purify(data_sketches)  # data clean.  # remove toolong and too stort sketches.
        self.sketches = data_sketches.copy()
        self.sketches_normed = self.normalize(data_sketches)
        self.Nmax = self.max_size(data_sketches)  # max size of a sketch.

    def max_size(self, sketches):
        """返回所有sketch中 转折最多的一个sketch"""
        sizes = [len(sketch) for sketch in sketches]
        return max(sizes)

    def purify(self, sketches):
        data = []
        for sketch in sketches:
            if hp.max_seq_length >= sketch.shape[0] > hp.min_seq_length:  # remove small and too long sketches.
                sketch = np.minimum(sketch, 1000)  # remove large gaps.
                sketch = np.maximum(sketch, -1000)
                sketch = np.array(sketch, dtype=np.float32)  # change it into float32
                data.append(sketch)
        return data

    def calculate_normalizing_scale_factor(self, sketches):
        data = []
        for sketch in sketches:
            for stroke in sketch:
                data.append(stroke)
        return np.std(np.array(data))

    def normalize(self, sketches):
        """Normalize entire dataset (delta_x, delta_y) by the scaling factor."""
        data = []
        scale_factor = self.calculate_normalizing_scale_factor(sketches)
        for sketch in sketches:
            sketch[:, 0:2] /= scale_factor
            data.append(sketch)
        return data

    def make_batch(self, batch_size):
        """
        :param batch_size:
        :return:
        """
        batch_idx = np.random.choice(len(self.sketches_normed), batch_size)
        batch_sketches = [self.sketches_normed[idx] for idx in batch_idx]
        batch_sketches_graphs = [self.sketches[idx] for idx in batch_idx]
        sketches = []
        lengths = []
        graphs = []  # (batch_size * graphs_num_constant, x, y)
        adjs = []
        index = 0
        for _sketch in batch_sketches:
            len_seq = len(_sketch[:, 0])  # sketch
            new_sketch = np.zeros((self.Nmax, 5))  # new a _sketch, all length of sketch in size is Nmax.
            new_sketch[:len_seq, :2] = _sketch[:, :2]

            # set p into one-hot.
            new_sketch[:len_seq - 1, 2] = 1 - _sketch[:-1, 2]
            new_sketch[:len_seq, 3] = _sketch[:, 2]

            # len to Nmax set as 0,0,0,0,1
            new_sketch[(len_seq - 1):, 4] = 1
            new_sketch[len_seq - 1, 2:4] = 0  # x, y, 0, 0, 1
            lengths.append(len(_sketch[:, 0]))  # lengths is _sketch length, not new_sketch length.
            sketches.append(new_sketch)
            index += 1

        for _each_sketch in batch_sketches_graphs:
            _graph_tensor, _adj_matrix = make_graph(_each_sketch, graph_num=hp.graph_number,
                                                    graph_picture_size=hp.graph_picture_size, mask_prob=hp.mask_prob)
            graphs.append(_graph_tensor)
            adjs.append(_adj_matrix)

        if hp.use_cuda:
            batch = torch.from_numpy(np.stack(sketches, 1)).cuda().float()  # (Nmax, batch_size, 5)
            graphs = torch.from_numpy(np.stack(graphs, 0)).cuda().float()  # (batch_size, len, 5)
            adjs = torch.from_numpy(np.stack(adjs, 0)).cuda().float()

        else:
            batch = torch.from_numpy(np.stack(sketches, 1)).float()  # (Nmax, batch_size, 5)
            graphs = torch.from_numpy(np.stack(graphs, 0)).float()
            adjs = torch.from_numpy(np.stack(adjs, 0)).float()

        return batch, lengths, graphs, adjs


sketch_dataset = SketchesDataset(hp.data_location, hp.category, "train")
hp.Nmax = sketch_dataset.Nmax


def sample_bivariate_normal(mu_x: torch.Tensor, mu_y: torch.Tensor,
                            sigma_x: torch.Tensor, sigma_y: torch.Tensor,
                            rho_xy: torch.Tensor, greedy=False):
    mu_x = mu_x.item()
    mu_y = mu_y.item()
    sigma_x = sigma_x.item()
    sigma_y = sigma_y.item()
    rho_xy = rho_xy.item()
    # inputs must be floats
    if greedy:
        return mu_x, mu_y
    mean = [mu_x, mu_y]

    sigma_x *= np.sqrt(hp.temperature)
    sigma_y *= np.sqrt(hp.temperature)

    cov = [[sigma_x * sigma_x, rho_xy * sigma_x * sigma_y],
           [rho_xy * sigma_x * sigma_y, sigma_y * sigma_y]]
    x = np.random.multivariate_normal(mean, cov, 1)
    return x[0][0], x[0][1]


def make_image(sequence, epoch, name='_output_'):
    strokes = np.split(sequence, np.where(sequence[:, 2] > 0)[0] + 1)
    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    for s in strokes:
        plt.plot(s[:, 0], -s[:, 1])
    canvas = plt.get_current_fig_manager().canvas
    canvas.draw()
    pil_image = PIL.Image.frombytes('RGB', canvas.get_width_height(),
                                    canvas.tostring_rgb())
    name = f"./{hp.model_save}/" + str(epoch) + name + '.jpg'
    pil_image.save(name, "JPEG")
    plt.close("all")


################################# Diffusion Model
class DiffusionSketchModel:
    def __init__(self):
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
        
        # Optimizers
        self.optimizer = optim.Adam(self.model.parameters(), hp.lr)
        self.eta_step = hp.eta_min

    def lr_decay(self, optimizer: optim):
        """Decay learning rate by a factor of lr_decay"""
        for param_group in optimizer.param_groups:
            if param_group['lr'] > hp.min_lr:
                param_group['lr'] *= hp.lr_decay
        return optimizer

    def make_target(self, batch, lengths):
        """
        batch torch.Size([129, 100, 5])  Nmax batch_size
        """
        if hp.use_cuda:
            eos = torch.stack([torch.Tensor([0, 0, 0, 0, 1])] * batch.size()[1]).cuda().unsqueeze(
                0)  # torch.Size([1, 100, 5])
        else:
            eos = torch.stack([torch.Tensor([0, 0, 0, 0, 1])] * batch.size()[1]).unsqueeze(0)  # max of len(strokes)

        batch = torch.cat([batch, eos], 0)
        mask = torch.zeros(hp.Nmax + 1, batch.size()[1])
        for indice, length in enumerate(lengths):  # len(lengths) = batchsize
            mask[:length, indice] = 1
        if hp.use_cuda:
            mask = mask.cuda()
        dx = torch.stack([batch.data[:, :, 0]] * hp.M, 2)  # torch.Size([130, 100, 20])
        dy = torch.stack([batch.data[:, :, 1]] * hp.M, 2)  # torch.Size([130, 100, 20])
        p1 = batch.data[:, :, 2]  # torch.Size([130, 100])
        p2 = batch.data[:, :, 3]
        p3 = batch.data[:, :, 4]
        p = torch.stack([p1, p2, p3], 2)  # torch.Size([130, 100, 3])
        return mask, dx, dy, p

    def bivariate_normal_pdf(self, dx, dy, mu_x, mu_y, sigma_x, sigma_y, rho_xy):
        z_x = ((dx - mu_x) / sigma_x) ** 2
        z_y = ((dy - mu_y) / sigma_y) ** 2
        z_xy = (dx - mu_x) * (dy - mu_y) / (sigma_x * sigma_y)
        z = z_x + z_y - 2 * rho_xy * z_xy
        exp = torch.exp(-z / (2 * (1 - rho_xy ** 2)))
        norm = 2 * np.pi * sigma_x * sigma_y * torch.sqrt(1 - rho_xy ** 2)
        return exp / norm

    def reconstruction_loss(self, mask, dx, dy, p, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        pdf = self.bivariate_normal_pdf(dx, dy, mu_x, mu_y, sigma_x, sigma_y, rho_xy)  # torch.Size([130, 100, 20])
        # stroke
        LS = -torch.sum(mask * torch.log(1e-3 + torch.sum(pi * pdf, 2))) / float((hp.Nmax + 1) * hp.batch_size)
        # position
        LP = -torch.sum(p * torch.log(1e-3 + q)) / float((hp.Nmax + 1) * hp.batch_size)
        return LS + LP

    def diffusion_loss(self, noise_pred, noise_true, timesteps):
        """Compute diffusion loss"""
        # Simple MSE loss for noise prediction
        loss = nn.MSELoss()(noise_pred, noise_true)
        return loss

    def train(self, epoch):
        self.model.train()
        batch, lengths, graphs, adjs = sketch_dataset.make_batch(hp.batch_size)

        # Forward pass through diffusion model
        outputs = self.model(batch, lengths, graphs, adjs)
        
        # Prepare targets
        mask, dx, dy, p = self.make_target(batch, lengths)
        
        # Compute reconstruction loss
        recon_loss = self.reconstruction_loss(
            mask, dx, dy, p,
            outputs['pi'], outputs['mu_x'], outputs['mu_y'],
            outputs['sigma_x'], outputs['sigma_y'], outputs['rho_xy'], outputs['q']
        )
        
        # Compute diffusion loss
        # Sample noise for the latent representation
        noise_true = torch.randn_like(outputs['z'])
        diff_loss = self.diffusion_loss(outputs['noise_pred'], noise_true, outputs['timesteps'])
        
        # Combined loss
        total_loss = recon_loss + hp.diffusion_noise_weight * diff_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping
        nn.utils.clip_grad_norm(self.model.parameters(), hp.grad_clip)
        
        # Optimizer step
        self.optimizer.step()
        
        # Learning rate decay
        self.eta_step = 1 - (1 - hp.eta_min) * (hp.R ** epoch)
        
        # Print and save
        if epoch % 1 == 0:
            print(f'diffusion epoch -> {epoch}, total_loss: {total_loss.item():.4f}, '
                  f'recon_loss: {recon_loss.item():.4f}, diff_loss: {diff_loss.item():.4f}')
            self.optimizer = self.lr_decay(self.optimizer)
        
        if epoch == 0:
            return
        
        if epoch % 500 == 0:
            self.conditional_generation(epoch)
        
        if epoch % 1000 == 0:
            self.save(epoch)

    def save(self, epoch):
        torch.save(self.model.state_dict(), f'./{hp.model_save}/diffusion_model_epoch_{epoch}.pth')

    def load(self, model_name):
        saved_model = torch.load(model_name)
        self.model.load_state_dict(saved_model)

    def conditional_generation(self, epoch):
        """Generate samples using diffusion process"""
        batch, lengths, graphs, adjs = sketch_dataset.make_batch(1)
        
        # Set model to eval mode
        self.model.eval()
        
        with torch.no_grad():
            # Use original generation approach but with diffusion model
            z, _, _, _ = self.model.encoder(graphs, adjs)
            
            if hp.use_cuda:
                sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda()
            else:
                sos = torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1)
            
            s = sos
            seq_x = []
            seq_y = []
            seq_z = []
            hidden_cell = None
            
            for i in range(hp.Nmax):
                input_step = torch.cat([s, z.unsqueeze(0)], 2)
                
                # Decode using diffusion decoder
                pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = self.model.decoder(
                    input_step, z, hidden_cell
                )
                hidden_cell = (hidden, cell)
                
                # Sample next state
                s, dx, dy, pen_down, eos = self.sample_next_state(pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q)
                
                seq_x.append(dx)
                seq_y.append(dy)
                seq_z.append(pen_down)
                
                # Don't stop too early - generate at least 20 points
                if eos and i > 20:
                    print(f"Generated sequence ended at step {i}")
                    break
            
            # Convert to absolute coordinates
            x_sample = np.cumsum(seq_x, 0)
            y_sample = np.cumsum(seq_y, 0)
            z_sample = np.array(seq_z)
            sequence = np.stack([x_sample, y_sample, z_sample]).T
            
            # Visualize result
            make_image(sequence, epoch, name='_diffusion_output_')
    
    def sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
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
        x, y = self.sample_bivariate_normal(mu_x_val, mu_y_val, sigma_x_val, sigma_y_val, rho_xy_val)
        
        next_state = torch.zeros(5)
        next_state[0] = x
        next_state[1] = y
        next_state[q_idx + 2] = 1
        
        if pi.is_cuda:
            return next_state.cuda().view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
        else:
            return next_state.view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
    
    def sample_bivariate_normal(self, mu_x, mu_y, sigma_x, sigma_y, rho_xy, greedy=False):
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


def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}


if __name__ == "__main__":
    model = DiffusionSketchModel()
    print("Diffusion Model Parameters:")
    print(get_parameter_number(model.model))
    
    epoch_load = 0
    
    # Training loop
    for epoch in range(5000001):
        if epoch <= epoch_load:
            continue
        if epoch_load:
            model.load(f'./{hp.model_save}/diffusion_model_epoch_{epoch_load}.pth')
        model.train(epoch)
