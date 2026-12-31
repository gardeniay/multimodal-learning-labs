"""把常用主题缩写展开成便于和摘要匹配的检索语句。"""

import re

import numpy as np


PROFILES = {
    "cv": (
        "computer vision",
        "image recognition",
        "object detection",
        "image segmentation",
        "visual features",
        "vision transformer",
        "visual representation learning",
    ),
    "nlp": (
        "natural language processing",
        "large language models",
        "machine translation",
        "language understanding",
        "text retrieval",
        "sentences",
        "question answering",
    ),
    "rl": (
        "reinforcement learning",
        "policy optimization",
        "reward",
        "value function",
        "actor critic",
        "q-learning",
        "control policies",
        "agent",
    ),
    "multimodal": (
        "multimodal learning",
        "vision language models",
        "image text pairs",
        "visual question answering",
        "image captioning",
        "language image pre-training",
    ),
    "generative": (
        "generative models",
        "diffusion",
        "variational autoencoder",
        "image generation",
        "adversarial nets",
        "flow matching",
        "image synthesis",
        "video generation",
    ),
    "robotics": (
        "robotics",
        "embodied intelligence",
        "robot manipulation",
        "robot control",
        "vision language action",
        "robotic tasks",
        "robot policy",
    ),
}
ALIASES = {
    "计算机视觉": "cv",
    "自然语言处理": "nlp",
    "强化学习": "rl",
    "多模态": "multimodal",
    "生成模型": "generative",
    "具身智能": "robotics",
    "embodied ai": "robotics",
    "vlm": "multimodal",
    "生成式模型": "generative",
}
RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10))}


def parse_topics(value):
    topics = []
    for name in re.split("[,，]", value):
        name = name.strip()
        if not name:
            continue
        if (
            re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or name.startswith(".")
            or name.endswith(".")
            or name.split(".")[0].casefold() in RESERVED
        ):
            raise ValueError(f"主题不能用作文件夹名 {name!r}")
        if name.casefold() not in {t.casefold() for t in topics}:
            topics.append(name)
    if not topics:
        raise ValueError("请至少指定一个主题")
    return topics


def profile(topic):
    name = topic.casefold()
    key = ALIASES.get(name, name)
    for short, phrases in PROFILES.items():
        if key in (short, phrases[0]):
            return phrases
    return (topic,)


def classify(encoder, summaries, topics):
    phrases = [profile(t) for t in topics]
    prompts = [", ".join(p) for p in phrases]
    directions = encoder.encode(prompts, query=True)
    documents = encoder.encode(summaries)
    scores = documents @ directions.T
    return [topics[i] for i in np.argmax(scores, axis=1)]
