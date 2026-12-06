import torchvision
import os
import torch
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils.imgname import read_img_name
import seaborn as sns


def visual_segmentation(seg, image_filename, opt, class_id=1, gt=None, prompt_points=None):
    img_ori = cv2.imread(os.path.join(opt.data_subpath + '/img', image_filename))#cv2.imread默认读出来的是3维
    if img_ori is None:
        raise FileNotFoundError(os.path.join(opt.data_subpath, 'img', image_filename))
    table = np.array([[193, 182, 255], [219, 112, 147], [237, 149, 100], [211, 85, 186], [204, 209, 72],
                              [144, 255, 144], [0, 215, 255], [96, 164, 244], [128, 128, 240], [250, 206, 135]])
    seg0 = seg[0, :, :]
    if torch.is_tensor(seg0):
        seg0 = seg0.detach().cpu().numpy()

    image_h, image_w = img_ori.shape[:2]
    mask_h, mask_w = seg0.shape
    if seg0.shape != (image_h, image_w):
        seg0 = cv2.resize(
            seg0.astype(np.uint8),
            (image_w, image_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    # CAMUS evaluates one anatomical class per sample, so seg0 is a binary
    # mask. class_id selects its display colour; True selects the pixels.
    if torch.is_tensor(class_id):
        class_id = class_id.item()
    class_id = int(class_id)
    if not 1 <= class_id < opt.classes:
        raise ValueError(f"class_id must be in [1, {opt.classes - 1}], got {class_id}")
    color = table[class_id - 1]
    foreground = seg0.astype(bool)

    def add_title(image, title):
        image = image.copy()
        cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(image, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    panels = [add_title(img_ori, "Image")]

    if gt is not None:
        gt0 = gt[0, :, :]
        if torch.is_tensor(gt0):
            gt0 = gt0.detach().cpu().numpy()
        if gt0.shape != (image_h, image_w):
            gt0 = cv2.resize(gt0.astype(np.uint8), (image_w, image_h),
                             interpolation=cv2.INTER_NEAREST)
        gt_mask = gt0.astype(bool)

        # Use only two colours: ground truth blue and prediction red. Prediction
        # is drawn over the fill, then both complete contours are restored.
        comparison = img_ori.astype(np.float32)
        alpha = 0.35
        gt_color = np.array([255, 0, 0], dtype=np.float32)
        pred_color = np.array([0, 0, 255], dtype=np.float32)
        comparison[gt_mask] = ((1 - alpha) * comparison[gt_mask]
                               + alpha * gt_color)
        comparison[foreground] = ((1 - alpha) * comparison[foreground]
                                   + alpha * pred_color)
        comparison = np.clip(comparison, 0, 255).astype(np.uint8)

        gt_contours, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        pred_contours, _ = cv2.findContours(
            foreground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(comparison, pred_contours, -1, (0, 0, 255), 2)
        # Draw GT last so its blue boundary is always visible.
        cv2.drawContours(comparison, gt_contours, -1, (255, 0, 0), 2)
        panels.append(add_title(
            comparison, "Ground truth blue / prediction red"
        ))
    else:
        comparison = img_ori.astype(np.float32)
        alpha = 0.35
        comparison[foreground] = ((1 - alpha) * comparison[foreground]
                                   + alpha * color.astype(np.float32))
        panels.append(add_title(
            np.clip(comparison, 0, 255).astype(np.uint8), "Prediction"
        ))

     # ===== 新增：画提示点十字 =====
    def _draw_cross(img, x, y, color=(0, 255, 255), size=10, thickness=2):
        x, y = int(round(x)), int(round(y))
        x, y = int(round(x)), int(round(y))
        # 限制 x, y 在图内，防止越界
        x = max(size, min(x, image_w - size - 1))
        y = max(size, min(y, image_h - size - 1))
        cv2.line(img, (x - size, y), (x + size, y), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y - size), (x, y + size), color, thickness, cv2.LINE_AA)
        cv2.circle(img, (x, y), 2, color, -1, cv2.LINE_AA)

    if prompt_points is not None and len(prompt_points) > 0:
        size = max(6, image_w // 80)  # 根据图像大小自适应
        for p in panels:              # 把 Image 和 Prediction/GT 两个 panel 都画上
            for (x, y) in prompt_points:
                _draw_cross(
                    p,
                    x * image_w / mask_w,
                    y * image_h / mask_h,
                    size=size,
                )
    # ==============================

    comparison = np.concatenate(panels, axis=1)
    fulldir = os.path.join(opt.result_path, opt.modelname, f"class_{class_id}")
    os.makedirs(fulldir, exist_ok=True)
    cv2.imwrite(os.path.join(fulldir, image_filename), comparison)


def visual_segmentation_sets(seg, image_filename, opt):
    img_path = os.path.join(opt.data_subpath + '/img', image_filename)
    img_ori = cv2.imread(os.path.join(opt.data_subpath + '/img', image_filename))
    img_ori0 = cv2.imread(os.path.join(opt.data_subpath + '/img', image_filename))
    img_ori = cv2.resize(img_ori, dsize=(256, 256))
    img_ori0 = cv2.resize(img_ori0, dsize=(256, 256))
    overlay = img_ori * 0
    img_r = img_ori[:, :, 0]
    img_g = img_ori[:, :, 1]
    img_b = img_ori[:, :, 2]
    table = np.array([[96, 164, 244], [193, 182, 255], [219, 112, 147], [237, 149, 100], [211, 85, 186], [204, 209, 72],
                              [144, 255, 144], [0, 215, 255], [128, 128, 240], [250, 206, 135]])
    print(seg.shape)
    seg0 = seg[0, :, :]
    print(seg0.shape)        
    for i in range(1, opt.classes):
        img_r[seg0 == i] = table[i - 1, 0]
        img_g[seg0 == i] = table[i - 1, 1]
        img_b[seg0 == i] = table[i - 1, 2]
            
    overlay[:, :, 0] = img_r
    overlay[:, :, 1] = img_g
    overlay[:, :, 2] = img_b
    overlay = np.uint8(overlay)
 
    img = cv2.addWeighted(img_ori0, 0.4, overlay, 0.6, 0) 
    #img = img_ori0
          
    fulldir = opt.result_path + "/" +opt.modelname + "/"
    #fulldir = opt.result_path + "/" + "GT" + "/"
    if not os.path.isdir(fulldir):
        os.makedirs(fulldir)
    cv2.imwrite(fulldir + image_filename, img)

def visual_segmentation_sets_with_pt(seg, image_filename, opt, pt):
    img_path = os.path.join(opt.data_subpath + '/img', image_filename)
    img_ori = cv2.imread(os.path.join(opt.data_subpath + '/img', image_filename))
    img_ori0 = cv2.imread(os.path.join(opt.data_subpath + '/img', image_filename))
    img_ori = cv2.resize(img_ori, dsize=(256, 256))
    img_ori0 = cv2.resize(img_ori0, dsize=(256, 256))
    overlay = img_ori * 0
    img_r = img_ori[:, :, 0]
    img_g = img_ori[:, :, 1]
    img_b = img_ori[:, :, 2]
    table = np.array([[96, 164, 244], [193, 182, 255], [219, 112, 147], [237, 149, 100], [211, 85, 186], [204, 209, 72],
                              [144, 255, 144], [0, 215, 255], [128, 128, 240], [250, 206, 135]])
    seg0 = seg[0, :, :]
            
    for i in range(1, opt.classes):
        img_r[seg0 == i] = table[i - 1, 0]
        img_g[seg0 == i] = table[i - 1, 1]
        img_b[seg0 == i] = table[i - 1, 2]
            
    overlay[:, :, 0] = img_r
    overlay[:, :, 1] = img_g
    overlay[:, :, 2] = img_b
    overlay = np.uint8(overlay)
 
    img = cv2.addWeighted(img_ori0, 0.4, overlay, 0.6, 0) 
    #img = img_ori0
    
    pt = np.array(pt.cpu())
    N = pt.shape[0]
    # for i in range(N):
    #     cv2.circle(img, (int(pt[i, 0]), int(pt[i, 1])), 6, (0,0,0), -1)
    #     cv2.circle(img, (int(pt[i, 0]), int(pt[i, 1])), 5, (0,0,255), -1)
    #     cv2.line(img, (int(pt[i, 0]-3), int(pt[i, 1])), (int(pt[i, 0])+3, int(pt[i, 1])), (0, 0, 0), 1)
    #     cv2.line(img, (int(pt[i, 0]), int(pt[i, 1])-3), (int(pt[i, 0]), int(pt[i, 1])+3), (0, 0, 0), 1)
          
    fulldir = opt.result_path + "/PT10-" + opt.modelname + "/"
    #fulldir = opt.result_path + "/PT3-" + "img" + "/"
    if not os.path.isdir(fulldir):
        os.makedirs(fulldir)
    cv2.imwrite(fulldir + image_filename, img)

def visual_segmentation_binary(seg, image_filename, opt):
    img_ori = cv2.imread(os.path.join(opt.data_path + '/img', image_filename))
    img_ori0 = cv2.imread(os.path.join(opt.data_path + '/img', image_filename))
    overlay = img_ori * 0
    img_r = img_ori[:, :, 0]
    img_g = img_ori[:, :, 1]
    img_b = img_ori[:, :, 2]
    seg0 = seg[0, :, :]
            
    for i in range(1, opt.classes):
        img_r[seg0 == i] = 255
        img_g[seg0 == i] = 255
        img_b[seg0 == i] = 255
            
    overlay[:, :, 0] = img_r
    overlay[:, :, 1] = img_g
    overlay[:, :, 2] = img_b
    overlay = np.uint8(overlay)
          
    fulldir = opt.visual_result_path + "/" + opt.modelname + "/"
    if not os.path.isdir(fulldir):
        os.makedirs(fulldir)
    cv2.imwrite(fulldir + image_filename, overlay)
