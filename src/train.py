#!/usr/bin/env python3
"""train.py
Минимальный тренировочный скрипт (заглушка) — загружает случайные тензоры и делает проходы.
"""
import torch, argparse, os
from model import SimpleUNet

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--save', default='models/unet_sample.pth')
    args = parser.parse_args()
    model = SimpleUNet(in_ch=3, out_ch=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        x = torch.rand(1,3,128,128)
        y = (torch.rand(1,1,128,128) > 0.9).float()
        pred = model(x)
        loss = torch.nn.functional.binary_cross_entropy(pred, y)
        opt.zero_grad(); loss.backward(); opt.step()
        print(f'Epoch {epoch} loss={loss.item():.4f}')
    os.makedirs(os.path.dirname(args.save) or '.', exist_ok=True)
    torch.save(model.state_dict(), args.save)
    print('Saved model to', args.save)

if __name__ == '__main__':
    main()
