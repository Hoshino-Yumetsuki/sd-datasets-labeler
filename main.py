import argparse
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time

import base64
import numpy as np
import onnxruntime as rt
import pandas as pd
from PIL import Image
import huggingface_hub
import cv2
from openai import OpenAI


# =============================
# Model repositories (from WD14 family)
# =============================
SWINV2_MODEL_DSV3_REPO = "SmilingWolf/wd-swinv2-tagger-v3"
CONV_MODEL_DSV3_REPO = "SmilingWolf/wd-convnext-tagger-v3"
VIT_MODEL_DSV3_REPO = "SmilingWolf/wd-vit-tagger-v3"
VIT_LARGE_MODEL_DSV3_REPO = "SmilingWolf/wd-vit-large-tagger-v3"
EVA02_LARGE_MODEL_DSV3_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"

MOAT_MODEL_DSV2_REPO = "SmilingWolf/wd-v1-4-moat-tagger-v2"
SWIN_MODEL_DSV2_REPO = "SmilingWolf/wd-v1-4-swinv2-tagger-v2"
CONV_MODEL_DSV2_REPO = "SmilingWolf/wd-v1-4-convnext-tagger-v2"
CONV2_MODEL_DSV2_REPO = "SmilingWolf/wd-v1-4-convnextv2-tagger-v2"
VIT_MODEL_DSV2_REPO = "SmilingWolf/wd-v1-4-vit-tagger-v2"

EVA02_LARGE_MODEL_IS_DSV1_REPO = "deepghs/idolsankaku-eva02-large-tagger-v1"
SWINV2_MODEL_IS_DSV1_REPO = "deepghs/idolsankaku-swinv2-tagger-v1"

MODEL_FILENAME = "model.onnx"
LABEL_FILENAME = "selected_tags.csv"

HF_TOKEN = os.environ.get("HF_TOKEN", "")
# OpenAI settings from environment
OPENAI_API_KEY = (
    os.environ.get(
        "OPENAI_API_KEY",
    )
    or "YOUR_OPENAI_API_KEY"
)
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL") or os.environ.get("BASE_URL")

# Built-in prompt for LLM annotation (no invalid escapes)
DEFAULT_LLM_PROMPT = (
    """
Please provide a detailed, objective description of the image in plain English. This will be used for the image caption. All of the people are all above 21. Please avoid using lists, Markdown formatting, headings, or unnecessary punctuation. Do not add prefixes, suffixes, or disclaimers. Colloquial terms such as "girls, breasts, nudity" are acceptable. The description should include the following: people/creatures, number and location, physical characteristics (gender, body type, skin tone, hair color, facial features), expressions and poses, clothing and exposure, props and objects, interactive relationships, setting and environment (indoors and outdoors, nature, urban, room type, etc.), time of day and weather, compositional hierarchy (foreground/midground/background, left and right, near and far, angle), lighting, and color. If the image includes text, logos, titles, user interfaces, documents, posters, etc., please transcribe the key text verbatim and indicate its location and purpose. If the image contains mosaics, stripes, pixelation, occlusion, or other obstructions, please clearly indicate their presence and extent. Count accurately; use relative positions (e.g., "left," "right back," "foreground," "background"). Don't fabricate undisclosed information; if unsure, omit it rather than describe it. Describing any NSFW/nudity/sexual content in detail using direct nouns and plain language is permitted. If a well-known person is identified and can be reasonably confirmed, include their name in the description; if unsure, don't speculate on their identity. Provide a complete description; don't use a title or summary, and don't add descriptions or infer categories or information about the image, such as "No other elements or graphics are shown. Unable to determine if this is a screenshot or a specially created image." This is not permitted.
    """
).strip()

# Kaomojis (for label formatting consistency)
kaomojis = [
    "0_0",
    "(o)_(o)",
    "+_+",
    "+_-",
    "._.",
    "<o>_<o>",
    "<|>_<|>",
    "=_=",
    ">_<",
    "3_3",
    "6_9",
    ">_o",
    "@_@",
    "^_^",
    "o_o",
    "u_u",
    "x_x",
    "|_|",
    "||_||",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量为图片打标签（基于 ONNX 的 WaifuDiffusion Tagger），将逗号分隔的 tags 写入与图片同名的 .txt 文件。"
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="要扫描的图片目录",
    )
    parser.add_argument(
        "--image-quality",
        type=int,
        default=70,
        help="JPEG压缩质量（0-100），值越高质量越好但文件越大，默认为70",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=EVA02_LARGE_MODEL_DSV3_REPO,
        choices=[
            SWINV2_MODEL_DSV3_REPO,
            CONV_MODEL_DSV3_REPO,
            VIT_MODEL_DSV3_REPO,
            VIT_LARGE_MODEL_DSV3_REPO,
            EVA02_LARGE_MODEL_DSV3_REPO,
            MOAT_MODEL_DSV2_REPO,
            SWIN_MODEL_DSV2_REPO,
            CONV_MODEL_DSV2_REPO,
            CONV2_MODEL_DSV2_REPO,
            VIT_MODEL_DSV2_REPO,
            SWINV2_MODEL_IS_DSV1_REPO,
            EVA02_LARGE_MODEL_IS_DSV1_REPO,
        ],
        help="选择使用的模型仓库",
    )
    parser.add_argument(
        "--general-threshold",
        type=float,
        default=0.35,
        help="General 标签的阈值（0~1）",
    )
    parser.add_argument(
        "--character-threshold",
        type=float,
        default=0.85,
        help="Character 标签的阈值（0~1）",
    )
    parser.add_argument(
        "--mcut-general",
        action="store_true",
        help="为 General 标签启用 MCut 自适应阈值",
    )
    parser.add_argument(
        "--mcut-character",
        action="store_true",
        help="为 Character 标签启用 MCut 自适应阈值（最低 0.15）",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="递归扫描子目录",
    )
    parser.add_argument(
        "--include-characters",
        action="store_true",
        help="将角色标签也写入 .txt（与 General 一起，按置信度排序）",
    )
    parser.add_argument(
        "--include-rating",
        action="store_true",
        help="将 rating 写为第一行（如 rating:safe/explicit 等）",
    )
    parser.add_argument(
        "--tag-separator",
        type=str,
        default=", ",
        help="标签分隔符（默认 ', '）",
    )
    parser.add_argument(
        "--exts",
        type=str,
        default="jpg,jpeg,png,webp,bmp,gif",
        help="要处理的图片扩展名，逗号分隔",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace 访问令牌（默认读取环境变量 HF_TOKEN）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多处理多少张图片（用于抽样/测试）",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="仅使用 CPU 执行（避免 GPU Provider 初始化卡住）",
    )
    # OpenAI options
    parser.add_argument(
        "--openai-model",
        type=str,
        default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="用于视觉标注的 OpenAI 模型名（支持 OpenAI 兼容服务）",
    )
    parser.add_argument(
        "--openai-max-tokens",
        type=int,
        default=256,
        help="LLM 输出的最大 tokens 数",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="最大并发处理数量（默认4）",
    )
    parser.add_argument(
        "--api-concurrent",
        type=int,
        default=3,
        help="同时进行的API请求数量（默认3）",
    )
    return parser.parse_args()


def load_labels(df: pd.DataFrame) -> Tuple[List[str], List[int], List[int], List[int]]:
    name_series = df["name"].map(
        lambda x: x.replace("_", " ") if x not in kaomojis else x
    )
    tag_names = name_series.tolist()
    rating_indexes = list(np.where(df["category"] == 9)[0])
    general_indexes = list(np.where(df["category"] == 0)[0])
    character_indexes = list(np.where(df["category"] == 4)[0])
    return tag_names, rating_indexes, general_indexes, character_indexes


def mcut_threshold(probs: np.ndarray) -> float:
    sorted_probs = probs[probs.argsort()[::-1]]
    if sorted_probs.size < 2:
        return float(sorted_probs[0]) if sorted_probs.size == 1 else 0.0
    difs = sorted_probs[:-1] - sorted_probs[1:]
    t = difs.argmax()
    thresh = (sorted_probs[t] + sorted_probs[t + 1]) / 2
    return float(thresh)


def select_providers(force_cpu: bool = False) -> List[str]:
    """Auto-select ONNX Runtime providers.
    Prefer CUDA if available, else CPU. Keep CPU as fallback.
    Also consider DirectML or ROCm if present.
    """
    if force_cpu:
        return ["CPUExecutionProvider"]
    avail = set(rt.get_available_providers())
    # Preferred order
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "ROCMExecutionProvider" in avail:
        return ["ROCMExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class Predictor:
    def __init__(self, hf_token: Optional[str] = None, force_cpu: bool = False):
        self.model_target_size: Optional[int] = None
        self.last_loaded_repo: Optional[str] = None
        self.model: Optional[rt.InferenceSession] = None
        self.tag_names: List[str] = []
        self.rating_indexes: List[int] = []
        self.general_indexes: List[int] = []
        self.character_indexes: List[int] = []
        self.input_layout: str = "NHWC"  # or "NCHW"
        self.force_cpu = force_cpu
        self._model_lock = threading.Lock()  # 添加线程锁保护模型访问
        # Normalize token: treat empty string as None so public repos don't send invalid Authorization header
        env_token = HF_TOKEN if HF_TOKEN else None
        arg_token = hf_token if hf_token else None
        self.hf_token = arg_token if arg_token is not None else env_token

    def download_model(self, model_repo: str) -> Tuple[str, str]:
        logging.info(f"下载模型与标签: {model_repo}")
        csv_path = huggingface_hub.hf_hub_download(
            model_repo, LABEL_FILENAME, token=self.hf_token
        )
        model_path = huggingface_hub.hf_hub_download(
            model_repo, MODEL_FILENAME, token=self.hf_token
        )
        return csv_path, model_path

    def load_model(self, model_repo: str) -> None:
        if model_repo == self.last_loaded_repo and self.model is not None:
            return

        csv_path, model_path = self.download_model(model_repo)
        tags_df = pd.read_csv(csv_path)
        tag_names, rating_idx, general_idx, character_idx = load_labels(tags_df)
        self.tag_names = tag_names
        self.rating_indexes = rating_idx
        self.general_indexes = general_idx
        self.character_indexes = character_idx

        # Recreate InferenceSession with auto GPU selection
        providers = select_providers(self.force_cpu)
        logging.info(f"ONNX providers: {providers}")
        try:
            self.model = rt.InferenceSession(model_path, providers=providers)
        except Exception as e:
            logging.warning(f"GPU Provider 初始化失败，将回退到 CPU。错误: {e}")
            self.model = rt.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
        # 解析输入 shape，兼容 NHWC/NCHW
        in0 = self.model.get_inputs()[0]
        shape = tuple(in0.shape)
        # 判定布局
        try:
            if len(shape) >= 2 and (shape[-1] == 3 or str(shape[-1]) == "3"):
                self.input_layout = "NHWC"
            elif len(shape) >= 2 and (shape[1] == 3 or str(shape[1]) == "3"):
                self.input_layout = "NCHW"
            else:
                self.input_layout = "NHWC"
        except Exception:
            self.input_layout = "NHWC"
        # 选择一个合理的 target size（取除去 batch 与通道后的第一个确定维度）
        numeric_dims = [
            int(d)
            for d in shape
            if isinstance(d, (int, np.integer)) and d not in (1, 3)
        ]
        height = numeric_dims[0] if numeric_dims else 448
        self.model_target_size = int(height)

        self.last_loaded_repo = model_repo
        logging.info(f"模型已加载: input size = {self.model_target_size}")

    def prepare_image(self, image: Image.Image) -> np.ndarray:
        target_size = self.model_target_size
        assert target_size is not None, "Model not loaded"

        # 覆盖到白底，去透明
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, (255, 255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")

        # Pad 成正方形
        w, h = image.size
        max_dim = max(w, h)
        pad_left = (max_dim - w) // 2
        pad_top = (max_dim - h) // 2
        padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        padded.paste(image, (pad_left, pad_top))

        # Resize
        if max_dim != target_size:
            padded = padded.resize((target_size, target_size), Image.BICUBIC)

        # To numpy (H, W, C), RGB->BGR, float32
        arr = np.asarray(padded, dtype=np.float32)[:, :, ::-1]
        if self.input_layout == "NCHW":
            arr = np.transpose(arr, (2, 0, 1))  # (C, H, W)
        return np.expand_dims(arr, axis=0)

    def predict(
        self,
        image: Image.Image,
        model_repo: str,
        general_thresh: float,
        general_mcut_enabled: bool,
        character_thresh: float,
        character_mcut_enabled: bool,
    ) -> Tuple[str, Dict[str, float], Dict[str, float], Dict[str, float]]:
        with self._model_lock:  # 使用锁保护模型访问
            self.load_model(model_repo)

            inp = self.prepare_image(image)
            assert self.model is not None
            input_name = self.model.get_inputs()[0].name
            label_name = self.model.get_outputs()[0].name
            preds = self.model.run([label_name], {input_name: inp})[0]

        labels = list(zip(self.tag_names, preds[0].astype(float)))

        ratings_names = [labels[i] for i in self.rating_indexes]
        rating = dict(ratings_names)

        general_names = [labels[i] for i in self.general_indexes]
        if general_mcut_enabled:
            general_probs = np.array([x[1] for x in general_names])
            general_thresh = mcut_threshold(general_probs)
        general_res = {
            name: score for name, score in general_names if score > general_thresh
        }

        character_names = [labels[i] for i in self.character_indexes]
        if character_mcut_enabled:
            character_probs = np.array([x[1] for x in character_names])
            character_thresh = max(0.15, mcut_threshold(character_probs))
        character_res = {
            name: score for name, score in character_names if score > character_thresh
        }

        sorted_general = sorted(general_res.items(), key=lambda x: x[1], reverse=True)
        sorted_general_strings = [x[0] for x in sorted_general]
        sorted_general_strings = (
            ", ".join(sorted_general_strings).replace("(", r"\(").replace(")", r"\)")
        )

        return sorted_general_strings, rating, character_res, general_res


def compress_image(image: Image.Image, quality: int = 70) -> Tuple[bytes, str]:
    """使用 OpenCV 进行 JPEG 有损压缩。
    参数:
        image: 输入图像
        quality: JPEG 质量参数（0-100）
    返回:
        (bytes, mime): 压缩后的字节数据和 MIME 类型
    """
    if image.mode != "RGB":
        img_rgb = image.convert("RGB")
    else:
        img_rgb = image

    np_img = np.array(img_rgb)
    np_bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)

    # JPEG 有损压缩，文件小但有质量损失
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1]
    ext = ".jpg"
    mime = "image/jpeg"

    success, buf = cv2.imencode(ext, np_bgr, params)
    if not success:
        raise RuntimeError("图像 JPEG 压缩失败")

    return buf.tobytes(), mime


def compress_image_lossless_png(image: Image.Image) -> Tuple[bytes, str]:
    """兼容旧版本的函数，现在使用 JPEG 压缩。
    返回 (bytes, mime)
    """
    return compress_image(image)


def llm_annotate_image(
    image: Image.Image,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: Optional[str],
    base_url: Optional[str],
    image_quality: int = 70,
) -> str:
    """调用 OpenAI 兼容视觉模型进行标注。若未配置 API Key，则返回空字符串。"""
    global interrupt_received

    # 检查是否已经收到中断信号
    if interrupt_received:
        return ""

    if not api_key:
        return ""

    # 使用 JPEG 格式进行有损压缩，显著减小文件大小
    img_bytes, mime = compress_image(image, quality=image_quality)
    b64 = base64.b64encode(img_bytes).decode("utf-8")

    client = (
        OpenAI(api_key=api_key, base_url=base_url)  # 添加超时设置
        if base_url
        else OpenAI(api_key=api_key)  # 添加超时设置
    )

    try:
        # 在API请求前再次检查中断信号
        if interrupt_received:
            return ""

        # 直接进行API调用，不再使用额外的线程包装
        # 因为这个函数本身就会在线程池中被调用
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Explain this image:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        },
                    ],
                },
            ],
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content if resp.choices else "").strip()
    except Exception as e:
        logging.error(f"LLM 标注失败: {e}")
        import traceback

        logging.error(f"详细错误: {traceback.format_exc()}")
        return ""


def find_images(root: Path, exts: Iterable[str], recursive: bool) -> List[Path]:
    exts_norm = {"." + e.lower().lstrip(".") for e in exts}
    pattern = "**/*" if recursive else "*"
    images: List[Path] = []
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in exts_norm:
            images.append(p)
    return images


def write_final_txt(
    img_path: Path,
    llm_output: str,
    tag_output: str,
) -> bool:
    """写入结果到同名 .txt：
    第一部分为 LLM 输出；空一行；第二部分为 tag 输出。
    """
    out_path = img_path.with_suffix(".txt")
    llm_part = (llm_output or "").strip()
    tag_part = (tag_output or "").strip()
    if llm_part and tag_part:
        content = f"{llm_part}\n\n{tag_part}\n"
    elif llm_part and not tag_part:
        content = f"{llm_part}\n\n"
    elif not llm_part and tag_part:
        # 保留一个空行代表 LLM 区块
        content = f"\n{tag_part}\n"
    else:
        content = "\n"
    out_path.write_text(content, encoding="utf-8")
    return True


# 全局变量，用于标记是否收到中断信号
interrupt_received = False


# 信号处理函数
def signal_handler(_sig, _frame):
    global interrupt_received
    interrupt_received = True


def process_single_image(
    img_path: Path,
    predictor: Predictor,
    args: argparse.Namespace,
) -> Tuple[str, bool]:  # 返回 (status_message, success)
    """处理单张图片的函数，用于并发执行"""
    try:
        if interrupt_received:
            return f"中断: {img_path}", False

        with Image.open(img_path) as im:
            # 对于 GIF，取第一帧
            try:
                im.seek(0)
            except Exception:
                pass

            # 复制图像以避免在多线程中共享PIL对象
            im_copy = im.copy()

            # 模型预测和LLM标注可以并行执行
            with ThreadPoolExecutor(max_workers=2) as executor:
                # 提交模型预测任务
                model_future = executor.submit(
                    predictor.predict,
                    im_copy,
                    args.model,
                    args.general_threshold,
                    args.mcut_general,
                    args.character_threshold,
                    args.mcut_character,
                )

                # 提交LLM标注任务（如果配置了API Key）
                llm_future = None
                if OPENAI_API_KEY and OPENAI_API_KEY != "YOUR_OPENAI_API_KEY":
                    llm_future = executor.submit(
                        llm_annotate_image,
                        im_copy,
                        args.openai_model,
                        DEFAULT_LLM_PROMPT,
                        args.openai_max_tokens,
                        OPENAI_API_KEY,
                        OPENAI_BASE_URL,
                        args.image_quality,
                    )

                # 等待结果
                general_str, _, char_res, _ = model_future.result()
                llm_out = llm_future.result() if llm_future else ""

        # 组装 tag 输出
        final_tags = general_str
        if args.include_characters and char_res:
            chars_sorted = ", ".join(
                x for x, _ in sorted(char_res.items(), key=lambda x: x[1], reverse=True)
            )
            if final_tags:
                final_tags = args.tag_separator.join([final_tags, chars_sorted])
            else:
                final_tags = chars_sorted

        write_final_txt(
            img_path=img_path,
            llm_output=llm_out,
            tag_output=final_tags,
        )
        return f"完成: {img_path.name}", True

    except Exception as e:
        return f"失败: {img_path.name} | {e}", False


def main() -> None:
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(levelname)s] %(message)s",
    )

    if not args.input_dir.exists() or not args.input_dir.is_dir():
        raise SystemExit(f"输入目录不存在或不是目录: {args.input_dir}")

    exts = [e.strip() for e in args.exts.split(",") if e.strip()]
    images = find_images(args.input_dir, exts, args.recursive)
    if args.limit is not None:
        images = images[: args.limit]

    if not images:
        logging.warning("未在目录中找到匹配的图片")
        return

    logging.info(f"发现图片: {len(images)} 张")
    logging.info(f"使用 {args.max_workers} 个并发工作线程")

    predictor = Predictor(hf_token=args.hf_token, force_cpu=args.cpu_only)

    processed = 0
    failed = 0
    start_time = time.time()

    # 使用线程池并发处理图片
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # 提交所有任务
        future_to_path = {
            executor.submit(process_single_image, img_path, predictor, args): img_path
            for img_path in images
        }

        # 处理完成的任务
        for future in as_completed(future_to_path):
            if interrupt_received:
                logging.info("处理被用户中断")
                break

            img_path = future_to_path[future]
            try:
                status_msg, success = future.result()
                if success:
                    processed += 1
                    # 打印单张图片完成信息，包括输出文件路径
                    out_txt = img_path.with_suffix(".txt")
                    logging.info(f"完成: {img_path} -> {out_txt}")
                else:
                    failed += 1
                    logging.warning(status_msg)  # 打印失败信息

                # 每处理20张或最后一张时显示进度
                total_completed = processed + failed
                if total_completed % 20 == 0 or total_completed == len(images):
                    elapsed = time.time() - start_time
                    rate = total_completed / elapsed if elapsed > 0 else 0
                    logging.info(
                        f"进度 {total_completed}/{len(images)} | "
                        f"成功: {processed} 失败: {failed} | "
                        f"速度: {rate:.1f} 图片/秒"
                    )

            except Exception as e:
                failed += 1
                logging.warning(f"处理异常: {img_path} | {e}")

    elapsed = time.time() - start_time
    avg_rate = (processed + failed) / elapsed if elapsed > 0 else 0
    logging.info(
        f"✅ 处理完成 | 成功: {processed} 失败: {failed} | "
        f"总耗时: {elapsed:.1f}秒 | 平均速度: {avg_rate:.1f} 图片/秒"
    )


if __name__ == "__main__":
    main()
