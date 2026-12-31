"""从 ModelScope 下载指定模型。默认下载两项实验所需的权重。"""

import argparse
import hashlib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "models"
MODELS = {
    "base": "google/siglip2-base-patch16-224",
    "e5": "intfloat/multilingual-e5-small",
    "qwen": "Qwen/Qwen3-Embedding-0.6B",
    "so400m": "google/siglip2-so400m-patch14-384",
}
FILES = {
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(model):
    dest = ROOT / model.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://www.modelscope.cn/api/v1/models/{model}/repo/files"
    response = requests.get(url, params={"Revision": "master", "Recursive": "true"}, timeout=30)
    response.raise_for_status()
    remote = {entry["Path"]: entry for entry in response.json()["Data"]["Files"]}
    for name in sorted(FILES.intersection(remote), key=lambda f: remote[f]["Size"]):
        path = dest / name
        expected = remote[name]["Sha256"]
        if path.exists() and digest(path) == expected:
            continue
        print(f"{model} / {name} ({remote[name]['Size']:,} bytes)", flush=True)
        part = path.with_suffix(path.suffix + ".part")
        url = f"https://www.modelscope.cn/models/{model}/resolve/master/{name}"
        offset = part.stat().st_size if part.exists() else 0
        if offset >= remote[name]["Size"]:
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as r:
            r.raise_for_status()
            with part.open("ab" if r.status_code == 206 else "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
        if digest(part) != expected:
            raise ValueError(f"{name} 校验失败，请重新下载")
        part.replace(path)
    if not (dest / "model.safetensors").is_file():
        raise FileNotFoundError(f"未找到 {model} 的 safetensors 权重")
    print(f"已校验 {dest.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=MODELS, nargs="+", default=["qwen", "base", "so400m"])
    for key in parser.parse_args().only:
        download(MODELS[key])
