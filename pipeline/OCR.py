
from typing import List, Dict, Any, Tuple
import pytesseract
from PIL import Image
import cv2
import numpy as np

def PreprocessforOcr(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert("L"))
    arr = cv2.bilateralFilter(arr, 9, 75, 75)
    arr = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return Image.fromarray(arr)

def TesseractOcr(img: Image.Image) -> Dict[str, Any]:
    Prep = PreprocessforOcr(img)
    Data = pytesseract.image_to_data(prep, output_type=pytesseract.Output.DICT)
    Text = pytesseract.image_to_string(prep)
    Boxes = []
    for i in range(len(Data["text"])):
        if int(Data["conf"][i]) > 0 and Data["text"][i].strip():
            x, y, w, h = Data["left"][i], Data["top"][i], Data["width"][i], Data["height"][i]
            Boxes.append({"text": Data["text"][i], "bbox": [x, y, x+w, y+h]})
    return {"text": Text, "words": Boxes}
