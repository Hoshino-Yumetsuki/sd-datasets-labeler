import argparse
import logging
import os
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

import numpy as np
import onnxruntime as rt
import pandas as pd
from PIL import Image
import huggingface_hub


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
    return parser.parse_args()


def load_labels(df: pd.DataFrame) -> Tuple[List[str], List[int], List[int], List[int]]:
    name_series = df["name"].map(lambda x: x.replace("_", " ") if x not in kaomojis else x)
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


def select_providers() -> List[str]:
    """Auto-select ONNX Runtime providers.
    Prefer CUDA if available, else CPU. Keep CPU as fallback.
    Also consider DirectML or ROCm if present.
    """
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
    def __init__(self, hf_token: Optional[str] = None):
        self.model_target_size: Optional[int] = None
        self.last_loaded_repo: Optional[str] = None
        self.model: Optional[rt.InferenceSession] = None
        self.tag_names: List[str] = []
        self.rating_indexes: List[int] = []
        self.general_indexes: List[int] = []
        self.character_indexes: List[int] = []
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
        providers = select_providers()
        logging.info(f"ONNX providers: {providers}")
        try:
            self.model = rt.InferenceSession(model_path, providers=providers)
        except Exception as e:
            logging.warning(f"GPU Provider 初始化失败，将回退到 CPU。错误: {e}")
            self.model = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        _, height, width, _ = self.model.get_inputs()[0].shape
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
        general_res = {name: score for name, score in general_names if score > general_thresh}

        character_names = [labels[i] for i in self.character_indexes]
        if character_mcut_enabled:
            character_probs = np.array([x[1] for x in character_names])
            character_thresh = max(0.15, mcut_threshold(character_probs))
        character_res = {name: score for name, score in character_names if score > character_thresh}

        sorted_general = sorted(general_res.items(), key=lambda x: x[1], reverse=True)
        sorted_general_strings = [x[0] for x in sorted_general]
        sorted_general_strings = (
            ", ".join(sorted_general_strings).replace("(", r"\(").replace(")", r"\)")
        )

        return sorted_general_strings, rating, character_res, general_res


def find_images(root: Path, exts: Iterable[str], recursive: bool) -> List[Path]:
    exts_norm = {"." + e.lower().lstrip(".") for e in exts}
    pattern = "**/*" if recursive else "*"
    images: List[Path] = []
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in exts_norm:
            images.append(p)
    return images


def write_tags_txt(
    img_path: Path,
    general_tags: str,
    rating: Dict[str, float],
    character_res: Dict[str, float],
    include_characters: bool,
    include_rating: bool,
    sep: str,
) -> bool:
    out_path = img_path.with_suffix(".txt")
    # 始终覆盖写入

    lines: List[str] = []
    if include_rating and rating:
        # 取概率最高的 rating 作为第一行
        top = max(rating.items(), key=lambda x: x[1])[0]
        lines.append(top)

    final_tags = general_tags
    if include_characters and character_res:
        chars_sorted = ", ".join(x for x, _ in sorted(character_res.items(), key=lambda x: x[1], reverse=True))
        if final_tags:
            final_tags = sep.join([final_tags, chars_sorted])
        else:
            final_tags = chars_sorted

    lines.append(final_tags)
    out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return True


def main() -> None:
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
    predictor = Predictor(hf_token=args.hf_token)

    processed = 0
    skipped = 0
    failed = 0
    for idx, img_path in enumerate(images, 1):
        try:
            with Image.open(img_path) as im:
                # 对于 GIF，取第一帧
                try:
                    im.seek(0)
                except Exception:
                    pass

                general_str, rating, char_res, _ = predictor.predict(
                    image=im,
                    model_repo=args.model,
                    general_thresh=args.general_threshold,
                    general_mcut_enabled=args.mcut_general,
                    character_thresh=args.character_threshold,
                    character_mcut_enabled=args.mcut_character,
                )

            changed = write_tags_txt(
                img_path=img_path,
                general_tags=general_str,
                rating=rating,
                character_res=char_res,
                include_characters=args.include_characters,
                include_rating=args.include_rating,
                sep=args.tag_separator,
            )
            if changed:
                processed += 1
                logging.info(f"完成: {img_path} -> {img_path.with_suffix('.txt')}")
            else:
                skipped += 1
            if idx % 20 == 0 or idx == len(images):
                logging.info(f"进度 {idx}/{len(images)} | 已写入: {processed} 跳过: {skipped} 失败: {failed}")
        except Exception as e:
            failed += 1
            logging.warning(f"处理失败: {img_path} | {e}")

    logging.info(f"完成 | 已写入: {processed} 跳过: {skipped} 失败: {failed}")


if __name__ == "__main__":
    main()