"""Grad-CAM utilities. Heatmaps explain model sensitivity, not disease localization."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def target_layer_for(model):
    if hasattr(model, "features"):
        return model.features
    if hasattr(model, "layer4"):
        return model.layer4
    raise ValueError("No supported convolutional target layer found for Grad-CAM.")


def gradcam_overlay(model, input_tensor, class_index: int, original: Image.Image, device="cpu") -> Image.Image:
    layer = target_layer_for(model); activations, gradients = {}, {}
    def save_activation(_module, _inputs, output):
        activations["value"] = output
    def save_gradient(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]
    h1 = layer.register_forward_hook(save_activation)
    h2 = layer.register_full_backward_hook(save_gradient)
    try:
        model.eval(); model.zero_grad(set_to_none=True)
        model_input = input_tensor.to(device).requires_grad_(True)
        logits = model(model_input); logits[0, class_index].backward()
        acts, grads = activations["value"], gradients["value"]
        weights = grads.mean(dim=(2,3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        size = int(input_tensor.shape[-1])
        cam = F.interpolate(cam, size=(size,size), mode="bilinear", align_corners=False)[0,0]
        cam = cam.detach().cpu().numpy(); cam = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
        heat = np.zeros((*cam.shape,3), dtype=np.uint8)
        heat[:,:,0] = (255*cam).astype(np.uint8); heat[:,:,1] = (255*np.sqrt(cam)*(1-cam)).astype(np.uint8); heat[:,:,2]=(255*(1-cam)).astype(np.uint8)
        source = original.convert("RGB")
        w,h=source.size; scale=size/max(w,h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        resized=source.resize((nw,nh),Image.Resampling.BILINEAR)
        base=Image.new("RGB",(size,size),(0,0,0)); base.paste(resized,((size-nw)//2,(size-nh)//2))
        return Image.blend(base, Image.fromarray(heat), alpha=.38)
    finally:
        h1.remove(); h2.remove()
