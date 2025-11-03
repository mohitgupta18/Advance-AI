
from typing import Optional, Dict, Any
import numpy as np
from PIL import Image
import cv2
import os
import uuid

def AttentionHeatmap(img: Image.Image, model_out: Dict[str, Any], out_dir: str = "artifacts") -> Optional[str]:
    """Turn last-layer attentions into a simple page-level heatmap (demo)."""
    attns = model_out.get("attentions")
    if not attns:
        return None
    os.makedirs(out_dir, exist_ok=True)
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    a = attns[-1].numpy()
    heat = a.mean(axis=0).mean(axis=0)
    hm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hm = cv2.resize(hm.reshape(1, -1), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(arr, 0.6, hm_color, 0.4, 0)
    out_path = os.path.join(out_dir, f"heatmap_{uuid.uuid4().hex}.png")
    Image.fromarray(overlay).save(out_path)
    return out_path
