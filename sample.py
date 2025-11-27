import torch
from diffusion import Diffusion
from model import SimpleUnet
from utils import save_images
import argparse

def sample(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleUnet().to(device)
    ckpt = torch.load(args.ckpt_path)
    model.load_state_dict(ckpt)
    diffusion = Diffusion(img_size=28, device=device)
    x = diffusion.sample(model, n=args.n)
    save_images(x, f"sample.jpg")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--n', type=int, default=16)
    args = parser.parse_args()
    sample(args)
