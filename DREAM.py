import torch
import torch.nn.functional as F
from tqdm import tqdm
from diffusion import Diffusion

class DREAMDiffusion(Diffusion):
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=28, device="cpu"):
        super().__init__(noise_steps, beta_start, beta_end, img_size, device)

    def p_losses(self, model, x_start, t, noise=None, order=1.0):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        
        x_noisy = sqrt_alpha_hat * x_start + sqrt_one_minus_alpha_hat * noise
        
        with torch.no_grad():
            model.eval()
            noise_pred_frozen = model(x_noisy, t)
            model.train()
            
        error = noise - noise_pred_frozen
        
        one_minus_alpha_hat = 1 - self.alpha_hat[t][:, None, None, None]

        coeff1 = torch.pow(one_minus_alpha_hat, (order + 1) / 2)
        x_noisy_rectified = x_noisy + coeff1 * error

        coeff2 = torch.pow(one_minus_alpha_hat, order / 2)
        noise_target_rectified = noise + coeff2 * error
        
        noise_pred = model(x_noisy_rectified, t)
        
        loss = F.mse_loss(noise_pred, noise_target_rectified)
        return loss