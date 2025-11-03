
from typing import Dict, Any
from PIL import Image
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL = "naver-clova-ix/donut-base-finetuned-docvqa" 
_processor = DonutProcessor.from_pretrained(_MODEL)
_model = VisionEncoderDecoderModel.from_pretrained(_MODEL).to(_DEVICE)

def DonutInfer(img: Image.Image) -> Dict[str, Any]:
    Task_prompt = "<s_docvqa><s_question>document summary</s_question><s_answer>"
    Pixel = _processor(img, return_tensors="pt").pixel_values.to(_DEVICE)
    Decoder_input_ids = _processor.tokenizer(Task_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(_DEVICE)
    with torch.no_grad():
        out_ids = _model.generate(Pixel, decoder_input_ids=Decoder_input_ids, max_length=256)
    text = _processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    answers = {"document_type": "invoice" if "invoice" in text.lower() else "resume" if "resume" in text.lower() else "report",
               "raw_summary": text}
    return {"model": "donut", "answers": answers, "attentions": None}
