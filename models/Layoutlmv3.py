
from typing import Dict, Any
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForDocumentQuestionAnswering

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL = "impira/layoutlm-document-qa"
_processor = AutoProcessor.from_pretrained(_MODEL)
_model = AutoModelForDocumentQuestionAnswering.from_pretrained(_MODEL).to(_DEVICE)

def Layoutlmv3Infer(img: Image.Image) -> Dict[str, Any]:
    questions = {
        "document_type": "What type of document is this?",
        "invoice_no": "What is the invoice number?",
        "total_amount": "What is the total amount?",
        "vendor": "What is the vendor or company name?",
        "candidate_name": "What is the candidate name?",
    }
    answers = {}
    attentions = []

    for key, q in questions.items():
        enc = _processor(img, q, return_tensors="pt").to(_DEVICE)
        with torch.no_grad():
            out = _model(**enc, output_attentions=True)
        start = int(out.start_logits.argmax())
        end = int(out.end_logits.argmax())
        tok_ids = enc["input_ids"][0][start:end+1]
        tok_str = _processor.tokenizer.decode(tok_ids, skip_special_tokens=True)
        if tok_str:
            answers[key] = tok_str.strip()
        if out.attentions:
            attentions.append(out.attentions[-1].detach().cpu())
    doc_type = "invoice" if answers.get("invoice_no") or answers.get("total_amount") else \
               "resume" if answers.get("candidate_name") else "report"
    answers["document_type"] = doc_type
    return {"model": "layoutlmv3", "answers": answers, "attentions": attentions}
