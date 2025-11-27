import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
import logging
from utils import *
from model import SimpleUnet
from DREAM import DREAMDiffusion

logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%I:%M:%S")

class Args:
    run_name = "DREAM_Uncondtional"
    epochs = 500
    batch_size = 12
    image_size = 28
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = 3e-4
    order = 1.0 # DREAM order parameter

def train(args):
    setup_logging(args.run_name)
    device = args.device
    dataloader = get_data(args)
    model = SimpleUnet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    # mse = nn.MSELoss() # Not used directly, handled in p_losses
    diffusion = DREAMDiffusion(img_size=args.image_size, device=device)
    logger = logging.getLogger()
    l = len(dataloader)

    for epoch in range(args.epochs):
        logging.info(f"Starting epoch {epoch}:")
        pbar = tqdm(dataloader)
        for i, (images, _) in enumerate(pbar):
            images = images.to(device)
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            
            # Use DREAM p_losses which handles rectification and loss calculation
            loss = diffusion.p_losses(model, images, t, order=args.order)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix(MSE=loss.item())

        sampled_images = diffusion.sample(model, n=images.shape[0])
        save_images(sampled_images, os.path.join("results", args.run_name, f"{epoch}.jpg"))
        torch.save(model.state_dict(), os.path.join("models", args.run_name, f"ckpt.pt"))

if __name__ == '__main__':
    args = Args()
    train(args)
