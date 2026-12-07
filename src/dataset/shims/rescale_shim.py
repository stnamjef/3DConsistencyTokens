import cv2
import torch

from einops import rearrange


def rescale_image(image, target_shape):
    h, w = target_shape
    image_new = (image * 255).clip(min=0, max=255).type(torch.uint8)
    image_new = rearrange(image_new, "c h w -> h w c").detach().cpu().numpy()
    image_new = cv2.resize(image_new, (w, h), interpolation=cv2.INTER_LANCZOS4)
    image_new = torch.tensor(image_new / 255., dtype=image.dtype, device=image.device)
    return rearrange(image_new, "h w c -> c h w")


def rescale_images(images, target_shape):
    *batch, c, h_in, w_in = images.shape
    h_out, w_out = target_shape
    assert h_out % 2 == 0 and w_out % 2 == 0

    # Rescale all images
    images = images.reshape(-1, c, h_in, w_in)
    images = torch.stack([rescale_image(image, target_shape) for image in images])
    images = images.reshape(*batch, c, h_out, w_out)

    return images


def apply_rescale_shim_to_views(views, target_shape):
    # No need to rescale intrinsics, since it's normalized
    images = rescale_images(views["images"], target_shape)
    return {**views, "images": images}


def apply_rescale_shim(example, target_shape):
    return {
        **example,
        "context": apply_rescale_shim_to_views(example["context"], target_shape),
        "target": apply_rescale_shim_to_views(example["target"], target_shape),
    }
