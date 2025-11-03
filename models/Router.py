
from typing import Dict, Any
from PIL import Image

from .layoutlmv3 import layoutlmv3_infer
from .donut import donut_infer

def RouteAndInfer(img: Image.Image) -> Dict[str, Any]:
    w, h = img.size
    if max(w, h) > 1200:
        return layoutlmv3_infer(img)
    else:
        return donut_infer(img)
