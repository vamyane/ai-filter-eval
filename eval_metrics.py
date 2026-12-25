#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_metrics.py — 「误杀率优先」的分层评测指标计算器（零依赖，Python 3.8+）

适用：任何「先过滤、再判类」的内容/线索筛选链路。例如：
  规则层（关键词/地域）→ AI 判定层（模型判同行/营销）→ 人工确认

输入是一个 JSON 数组，每个样本：

  {
    "id": 12,                          // 唯一编号（数字或字符串）
    "layer": "ai",                     // 样本取自哪一层：ai / rule / ...；不可标注的写 "no-info"
    "toolDecision": "skip",            // 工具判定：skip（丢弃/过滤掉）| pass（放行）
    "goldLabel": "keep",               // 金标准：skip（确实该丢）| keep（该留）| "pending" 待仲裁 | null 未标注
    "note": "……",                     // 可选：标注依据
    "title": "……"                     // 可选：仅用于明细展示
  }

正类 = 「应跳过（skip）」。业务上关心的是过滤器挡得准不准，所以核心指标是
**误杀率 = 把真客户判成跳过 = FP / (TP + FP)**，其次才是召回率/F1。

用法：
  python eval_metrics.py examples/sample_eval_set.json
  python eval_metrics.py eval_set.json --json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from collections import OrderedDict

VALID_DECISION = {"skip", "pass"}
VALID_GOLD = {"skip", "keep", "pending"}
SKIP_LAYERS = {"no-info"}  # 这些 layer 不参与指标


def _rate(num: int, den: int):
    """分母为 0 时返回 None（展示为 —），不要硬造 0%。"""
    return (num / den) if den else None


def _bucket(samples):
    """把可计分样本分成 TP / FP / FN / TN。正类 = skip。"""
    tp = [s for s in samples if s["toolDecision"] == "skip" and s["goldLabel"] == "skip"]
    fp = [s for s in samples if s["toolDecision"] == "skip" and s["goldLabel"] == "keep"]
    fn = [s for s in samples if s["toolDecision"] == "pass" and s["goldLabel"] == "skip"]
    tn = [s for s in samples if s["toolDecision"] == "pass" and s["goldLabel"] == "keep"]
    return tp, fp, fn, tn


def _stats(samples):
    tp, fp, fn, tn = _bucket(samples)
    n = len(tp) + len(fp) + len(fn) + len(tn)
    precision = _rate(len(tp), len(tp) + len(fp))
    recall = _rate(len(tp), len(tp) + len(fn))
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return OrderedDict(
        n=n,
        tp=len(tp), fp=len(fp), fn=len(fn), tn=len(tn),
        accuracy=_rate(len(tp) + len(tn), n),
        precision=precision,
        recall=recall,
        f1=f1,
        false_kill_rate=_rate(len(fp), len(tp) + len(fp)),   # 误杀率：真客户被丢掉
        leak_rate=_rate(len(fn), len(tp) + len(fn)),         # 漏放率：该丢的放进来了
        errors={"fp": [s.get("id") for s in fp], "fn": [s.get("id") for s in fn]},
    )


def evaluate(samples):
    """返回 {layers: {layer: stats}, overall: stats, pending: [...], unlabeled: [...]}。"""
    layers = OrderedDict()
    pending, unlabeled = [], []

    for s in samples:
        layer = s.get("layer") or "unknown"
        if layer in SKIP_LAYERS:
            continue
        dec, gold = s.get("toolDecision"), s.get("goldLabel")
        if dec not in VALID_DECISION:
            unlabeled.append(s.get("id"))
            continue
        if gold is None or gold == "":
            unlabeled.append(s.get("id"))
            continue
        if gold == "pending":
            pending.append(s.get("id"))
            continue
        if gold not in ("skip", "keep"):
            unlabeled.append(s.get("id"))
            continue
        layers.setdefault(layer, []).append(s)

    layer_stats = OrderedDict((name, _stats(items)) for name, items in layers.items())
    scored_all = [s for items in layers.values() for s in items]
    return {
        "layers": layer_stats,
        "overall": _stats(scored_all),
        "pending": pending,
        "unlabeled": unlabeled,
    }


def _pct(v):
    return "—" if v is None else "%.1f%%" % (v * 100)


def render(result):
    lines = []
    lines.append("分层指标（正类 = 应跳过；误杀率 = 真客户被丢 / 判为跳过的总数）")
    lines.append("")
    header = "| 判定层 | n | 跳过数 | 误杀(FP) | 漏放(FN) | 准确率 | 精确率 | 召回率 | F1 | 误杀率 | 漏放率 |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines += [header, sep]
    for name, st in list(result["layers"].items()) + [("**全链路**", result["overall"])]:
        label = name if name.startswith("**") else f"`{name}`"
        skipped = st["tp"] + st["fp"]
        lines.append("| %s | %d | %d | %d | %d | %s | %s | %s | %s | **%s** | %s |" % (
            label, st["n"], skipped, st["fp"], st["fn"],
            _pct(st["accuracy"]), _pct(st["precision"]), _pct(st["recall"]), _pct(st["f1"]),
            _pct(st["false_kill_rate"]), _pct(st["leak_rate"]),
        ))
    lines.append("")
    o = result["overall"]
    lines.append("混淆矩阵（全链路）：TP=%d  FP=%d  FN=%d  TN=%d" % (o["tp"], o["fp"], o["fn"], o["tn"]))
    if o["errors"]["fp"]:
        lines.append("  误杀样本（判跳过但应保留）：%s" % ", ".join(str(x) for x in o["errors"]["fp"]))
    if o["errors"]["fn"]:
        lines.append("  漏放样本（判放行但应跳过）：%s" % ", ".join(str(x) for x in o["errors"]["fn"]))
    if result["pending"]:
        lines.append("  待仲裁（不计入指标）：%s" % ", ".join(str(x) for x in result["pending"]))
    if result["unlabeled"]:
        lines.append("  未标注（不计入指标）：%s" % ", ".join(str(x) for x in result["unlabeled"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="分层评测指标计算器（误杀优先）")
    ap.add_argument("eval_set", help="评测集 JSON 文件（数组）")
    ap.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = ap.parse_args(argv)

    with io.open(args.eval_set, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        print("评测集必须是 JSON 数组", file=sys.stderr)
        return 2
    result = evaluate(raw)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
