import os
import torch
import requests
from PIL import Image
from io import BytesIO

from llava.constants import IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria


def load_image(image_file: str) -> Image.Image:
    if image_file.startswith("http"):
        resp = requests.get(image_file)
        img = Image.open(BytesIO(resp.content)).convert("RGB")
    else:
        img = Image.open(image_file).convert("RGB")
    return img


def main():
    # ========= 1. 配置模型路径 =========
    # 方案 A：直接用 HuggingFace 远程名字（最省事）
    use_local = True   # 如果你有完整本地权重，就改成 True

    if use_local:
        # 你刚才整理的本地权重目录
        model_path = r"weights"  # 改成你自己的路径
        # Vicuna 本地路径（或 HF 名字）
        model_base = r"models"  # 或 "lmsys/vicuna-7b-v1.5"
    else:
        model_path = "microsoft/llava-rad"
        model_base = "lmsys/vicuna-7b-v1.5"

    model_name = "llavarad"   # 这个字符串里带 llava + rad 就行
    conv_mode = "v1"

    # ========= 2. 加载模型 =========
    disable_torch_init()

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=model_name,
    )
    print("module has downloaded!!")

    # # ========= 3. 准备一张图像 + 文本 prompt =========
    # # 示例：用 Open-I 上一张胸片图片（有 pneumothorax）
    # image_file = "https://openi.nlm.nih.gov/imgs/512/253/253/CXR253_IM-1045-1001.png"
    # # 也可以改成本地路径，比如 "/data/cxr/example.png"

    # query = "<image>\nDescribe the findings of the chest x-ray.\n"

    # conv = conv_templates[conv_mode].copy()
    # conv.append_message(conv.roles[0], query)
    # conv.append_message(conv.roles[1], None)
    # prompt = conv.get_prompt()

    # image = load_image(image_file)
    # image_tensor = image_processor.preprocess(
    #     image, return_tensors="pt"
    # )["pixel_values"][0].half().unsqueeze(0).cuda()

    # input_ids = tokenizer_image_token(
    #     prompt,
    #     tokenizer,
    #     IMAGE_TOKEN_INDEX,
    #     return_tensors="pt"
    # ).unsqueeze(0).cuda()

    # stopping_criteria = KeywordsStoppingCriteria(["</s>"], tokenizer, input_ids)

    # # ========= 4. 推理 =========
    # with torch.inference_mode():
    #     output_ids = model.generate(
    #         input_ids,
    #         images=image_tensor,
    #         do_sample=False,
    #         temperature=0.0,
    #         max_new_tokens=1024,
    #         use_cache=True,
    #         stopping_criteria=[stopping_criteria],
    #     )

    # outputs = tokenizer.batch_decode(
    #     output_ids[:, input_ids.shape[1]:],
    #     skip_special_tokens=True
    # )[0].strip()

    # print("=== Model output ===")
    # print(outputs)


if __name__ == "__main__":
    main()
