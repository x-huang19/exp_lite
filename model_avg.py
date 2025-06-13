import torch
from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('dst', type=str)
parser.add_argument('src', type=str, nargs='+')
args = parser.parse_args()

if __name__ == '__main__':
    sd = torch.load(args.src[0], map_location='cpu')['state_dict']
    for ckpt in args.src[1:]:
        new_sd = torch.load(ckpt, map_location='cpu')['state_dict']
        for k, v in sd.items():
            sd[k] += new_sd[k]
    for k, v in sd.items():
        sd[k] = v / len(args.src)

    torch.save({'state_dict': sd}, args.dst)