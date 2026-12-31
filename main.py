"""多模态机器学习实验的命令行入口。"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP1 = ROOT / "Experiment1"
DB = ROOT / ".library" / "index.sqlite3"


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("数量必须为正整数")
    return n


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    noise = commands.add_parser("detect_noise", parents=[device], help="筛选图像噪声标签")
    noise.add_argument("--images", type=Path, default=EXP1 / "Experiment1_Image")
    noise.add_argument("--annotations", type=Path, default=EXP1 / "experiment_1_infos.json")
    noise.add_argument("--count", type=positive, default=50)
    noise.add_argument("--variant", choices=["base", "so400m"], default="so400m")
    noise.add_argument("--output", type=Path, help="结果保存目录")

    common = argparse.ArgumentParser(add_help=False, parents=[device])
    common.add_argument("--db", type=Path, default=DB, help="SQLite 索引路径")
    common.add_argument("--json", action="store_true", help="输出 JSON")
    common.add_argument("--html", type=Path, help="另存为本地结果页")
    for name, title in [("index_papers", "建立论文索引"), ("index_images", "建立图片索引")]:
        p = commands.add_parser(name, parents=[common], help=title)
        p.add_argument("path", type=Path)
    for name, title in [("add_paper", "归档一篇论文"), ("organize_papers", "批量归档论文")]:
        p = commands.add_parser(name, parents=[common], help=title)
        p.add_argument("path", type=Path)
        p.add_argument("--topics", required=True, help="以逗号分隔的主题，如 CV,NLP,RL")
        p.add_argument("--dest", type=Path, help="归档根目录，默认就地整理")
        p.add_argument("--dry-run", action="store_true", help="预览归档方案，不移动文件")
        p.add_argument("--copy", action="store_true", help="以复制代替移动")
    for name, title in [("search_paper", "查论文"), ("search_image", "以文搜图")]:
        p = commands.add_parser(name, parents=[common], help=title)
        p.add_argument("query", help="自然语言查询")
        p.add_argument("-k", "--top-k", type=positive, default=5)
        p.add_argument("--files-only", action="store_true", help="只显示文件路径")
    return cli


def main():
    args = parser().parse_args()
    try:
        if args.command == "detect_noise":
            from Experiment1.noise import detect

            out = args.output or (EXP1 / "results" / args.variant)
            detect(args.annotations, args.images, args.count, args.variant, out, args.device)
            return 0

        from Experiment2.library import run
        from Experiment2.display import console, save_html

        if args.html and args.html.suffix.lower() not in (".htm", ".html"):
            raise ValueError("请指定 .html 或 .htm 文件")
        if args.html and args.html.resolve() == args.db.resolve():
            raise ValueError("结果页和数据库须使用不同的路径")
        result = run(args)
        if args.html:
            save_html(args.html, result)
        if getattr(args, "files_only", False):
            result = [item["path"] for item in result["items"]]
            print(json.dumps(result, ensure_ascii=False) if args.json else "\n".join(result))
        elif args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            console(result)
        return 1 if isinstance(result, dict) and result.get("errors") else 0
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"执行失败  {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
