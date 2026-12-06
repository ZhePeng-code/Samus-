import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse

import cv2
import numpy as np
import torch

from models.model_dict import get_model
from utils.config import get_config
from utils.data_us import fixed_click


def parse_args():
    parser = argparse.ArgumentParser(description="Segment a single image with a trained SAMUS model")
    parser.add_argument("--image", type=str, required=True, help="path to the input image")
    parser.add_argument("--point", type=int, nargs=2, default=None, metavar=("X", "Y"),
                        help="click prompt (x y) in the original image; if omitted, --label or the image center is used")
    parser.add_argument("--label", type=str, default=None,
                        help="optional ground-truth mask; the click point is taken from its foreground")
    parser.add_argument("--task", type=str, default="US30K", help="task name used to load the config")
    parser.add_argument("--modelname", type=str, default="SAMUS", help="SAM, SAMUS or AutoSAMUS")
    parser.add_argument("--checkpoint", type=str, default=None, help="model weights, defaults to opt.load_path")
    parser.add_argument("--sam_ckpt", type=str, default="checkpoints/sam_vit_b_01ec64.pth",
                        help="pretrained SAM checkpoint used to build the model")
    parser.add_argument("--encoder_input_size", type=int, default=256)
    parser.add_argument("--low_image_size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=str, default="result/one_image", help="output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    opt = get_config(args.task)
    device = torch.device(opt.device)

    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(args.image)
    h0, w0 = image.shape
    size = args.encoder_input_size

    # same input format as the training/testing pipeline: grayscale, resized to encoder size, scaled to [0, 1]
    img_resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    img_tensor = torch.from_numpy(img_resized).float().div(255).unsqueeze(0).unsqueeze(0).to(device)

    # build the click prompt in the encoder frame
    if args.point is not None:
        px, py = args.point[0] * size / w0, args.point[1] * size / h0
        point_label = 1
    elif args.label is not None:
        mask_gt = cv2.imread(args.label, cv2.IMREAD_GRAYSCALE)
        if mask_gt is None:
            raise FileNotFoundError(args.label)
        mask_gt = cv2.resize(mask_gt, (size, size), interpolation=cv2.INTER_NEAREST)
        pt, point_label = fixed_click(np.array(mask_gt), 1)
        px, py = float(pt[0, 0]), float(pt[0, 1])
        point_label = int(point_label[0])
    else:
        px, py = size / 2, size / 2
        point_label = 1
        print("No --point/--label given, using the image center as the click prompt")

    coords = torch.tensor([[[px, py]]], dtype=torch.float32, device=device)
    labels = torch.tensor([[point_label]], dtype=torch.int, device=device)

    model = get_model(args.modelname, args=args, opt=opt)
    model.to(device)
    checkpoint = torch.load(args.checkpoint or opt.load_path, map_location=device)
    state_dict = {k[7:] if k.startswith("module.") else k: v for k, v in checkpoint.items()}
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        pred = model(img_tensor, (coords, labels))

    prob = torch.sigmoid(pred["masks"])[0, 0].cpu().numpy()
    prob = cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)
    mask = (prob > args.threshold).astype(np.uint8) * 255

    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    cv2.imwrite(os.path.join(args.out, name + "_mask.png"), mask)

    vis = cv2.imread(args.image)
    if vis is None:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
    cv2.imwrite(os.path.join(args.out, name + "_overlay.png"), vis)

    print("click point (original image):", (int(round(px * w0 / size)), int(round(py * h0 / size))),
          "label:", point_label)
    print("foreground pixels:", int((mask > 0).sum()), "/", h0 * w0)
    print("saved:", os.path.join(args.out, name + "_mask.png"), "and", name + "_overlay.png")


if __name__ == "__main__":
    main()
