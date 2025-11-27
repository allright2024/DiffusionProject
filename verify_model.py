import torch
from model import SimpleUnet

def verify_model():
    model = SimpleUnet()
    x = torch.randn(1, 1, 28, 28)
    t = torch.randint(0, 1000, (1,))
    out = model(x, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == x.shape
    print("Model verification passed!")

if __name__ == "__main__":
    verify_model()
