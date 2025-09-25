import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
import torch.nn as nn
import cv2

image = cv2.imread("./laplacian/img/DU_hole-76.jpg")
image = cv2.resize(image,(1920,1920))
img      = torch.from_numpy(np.expand_dims(np.transpose(np.array(image),(2,0,1)),0)).type(torch.FloatTensor)

def conv_gauss(img, kernel):
    img = torch.nn.functional.pad(img, (2, 2, 2, 2), mode='reflect')
    out = torch.nn.functional.conv2d(img, kernel, groups=img.shape[1])
    return out

gauss_kernel_pym = torch.tensor([[1., 4., 6., 4., 1],
                                 [4., 16., 24., 16., 4.],
                                 [6., 24., 36., 24., 6.],
                                 [4., 16., 24., 16., 4.],
                                 [1., 4., 6., 4., 1.]])
gauss_kernel_pym /= 256.
gauss_kernel_pym = gauss_kernel_pym.repeat(3, 1, 1, 1)

def downsample(x):
    return x[:, :, ::2, ::2]

def upsample(x):
    cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return conv_gauss(x_up, 4 * gauss_kernel_pym )

def pyramid_decom(img):
    current = img
    pyr = []
    for _ in range(3):
        filtered = conv_gauss(current,gauss_kernel_pym)
        down = downsample(filtered)
        up = upsample(down)
        if up.shape[2] != current.shape[2] or up.shape[3] != current.shape[3]:
            up = nn.functional.interpolate(up, size=(current.shape[2], current.shape[3]))
        diff = current - up
        pyr.append(diff)
        current = down
    return pyr

prymaid_results = pyramid_decom(img)
high_residual_0 = np.transpose(prymaid_results[0][0].numpy(),(1,2,0))
high_residual_0 = Image.fromarray(np.uint8(high_residual_0))
high_residual_0.save("./laplacian/result/H0.jpg")
high_residual_1 = np.transpose(prymaid_results[1][0].numpy(),(1,2,0))
high_residual_1 = Image.fromarray(np.uint8(high_residual_1))
high_residual_1.save("./laplacian/result/H1.jpg")


