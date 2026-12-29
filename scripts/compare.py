"""汇总各实验的训练与评估结果，生成对比表格（CSV + Markdown）。

用法::

    python scripts/compare.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "outputs" / "experiments"


def load_rows(names: list[str] | None = None) -> pd.DataFrame:
    names = names or sorted(p.name for p in EXP_ROOT.iterdir() if (p / "summary.json").exists())
    rows = []
    for name in names:
        exp_dir = EXP_ROOT / name
        summary_path, eval_path = exp_dir / "summary.json", exp_dir / "eval_summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        rows.append({
            "实验": name,
            "模型": summary["model"],
            "预训练": "是" if summary["pretrained"] else "否",
            "学习率": summary["hyperparams"].get("lr"),
            "批大小": summary["batch_size"],
            "轮数(实际/上限)": f"{summary['epochs_run']}/{summary['epochs_configured']}",
            "最优轮次": summary["best_epoch"],
            "验证准确率(%)": round(summary["best_val_acc"] * 100, 2),
            "测试准确率(%)": round(evaluation.get("accuracy", float("nan")) * 100, 2),
            "Macro-F1(%)": round(evaluation.get("macro_f1", float("nan")) * 100, 2),
            "参数量(M)": round(summary["model_stats"]["total_params"] / 1e6, 3),
            "MACs(M)": round(summary["model_stats"]["total_macs"] / 1e6, 2),
            "训练耗时(s)": round(summary["train_time_sec"], 1),
            "单张推理(ms)": evaluation.get("latency_on_eval_device", {}).get("ms_per_image", ""),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="实验对比汇总")
    parser.add_argument("--experiments", nargs="*", default=None)
    args = parser.parse_args()

    frame = load_rows(args.experiments)
    if frame.empty:
        raise SystemExit("没有可汇总的实验结果")
    frame = frame.sort_values("测试准确率(%)", ascending=False).reset_index(drop=True)

    out_csv = ROOT / "outputs" / "comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False, encoding="utf-8-sig")

    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join(
        ["---"] + ["---:"] * (len(frame.columns) - 1)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    markdown = "\n".join([header, separator, *body])
    (ROOT / "outputs" / "comparison.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
