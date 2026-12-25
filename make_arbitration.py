#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_arbitration.py — 把评测集里的「分歧」导出成一份给业务方看的仲裁清单（Markdown）

只导出需要人拍板的少数样本，而不是全部：
  1. 漏放：工具放行（pass），金标准是 skip
  2. 误杀：工具跳过（skip），金标准是 keep
  3. 待定：goldLabel == "pending"
  4. 规则层「策略性丢弃」：goldLabel == "keep" 且在 rule 层被丢（可选，仅当样本带 ruleKind）

不含任何链接/账号信息，样本字段原样带出（id / 工具判定 / 金标准 / 标注依据）。

用法：
  python make_arbitration.py eval_set.json --out 待仲裁清单.md
"""
from __future__ import annotations

import argparse
import io
import json
import sys


def collect(samples):
    leaked = [s for s in samples if s.get("toolDecision") == "pass" and s.get("goldLabel") == "skip"]
    false_kill = [s for s in samples if s.get("toolDecision") == "skip" and s.get("goldLabel") == "keep"]
    pending = [s for s in samples if s.get("goldLabel") == "pending"]
    rule_dropped = [
        s for s in samples
        if s.get("layer") == "rule" and s.get("toolDecision") == "skip"
        and s.get("goldLabel") == "keep" and s.get("ruleKind")
    ]
    return leaked, false_kill, pending, rule_dropped


def render(samples, title="待仲裁清单"):
    leaked, false_kill, pending, rule_dropped = collect(samples)
    out = [f"# {title}", "", "> 每条给出：样本编号、工具判定、标注依据。人工只需回「对 / 不对」。", ""]

    def section(heading, rows, verdict):
        out.append(f"## {heading}")
        out.append("")
        if not rows:
            out.append("（无）")
            out.append("")
            return
        for s in rows:
            out.append(f"### #{s.get('id')} ｜ {s.get('title') or '（无标题）'}")
            out.append("")
            out.append(f"- 工具判定：**{'跳过' if s.get('toolDecision') == 'skip' else '保留'}**")
            out.append(f"- 金标准：**{s.get('goldLabel')}**（{verdict}）")
            if s.get("note"):
                out.append(f"- 标注依据：{s['note']}")
            out.append("")
        out.append("")

    section(f"一、漏放（工具保留 / 金标准应跳过）· {len(leaked)} 条", leaked, "工具过早放行")
    section(f"二、误杀嫌疑（工具跳过 / 金标准应保留）· {len(false_kill)} 条", false_kill, "工具丢错了人")
    section(f"三、待定（信息不足，需人工看主页/上下文）· {len(pending)} 条", pending, "不强行二选一")
    section(f"四、规则层策略性丢弃（不是判错，是要不要留备选池）· {len(rule_dropped)} 条", rule_dropped, "策略选择")

    out += [
        "---",
        "",
        "## 怎么回",
        "",
        "- 第一、二节：各回「对」或「不对」",
        "- 第三节：回「是同行」或「是真客户」",
        "- 第四节：回「维持现状」或「留备选池」",
        "",
    ]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成待仲裁清单（Markdown）")
    ap.add_argument("eval_set", help="评测集 JSON 文件（数组）")
    ap.add_argument("--out", default="-", help="输出文件，默认 stdout")
    ap.add_argument("--title", default="待仲裁清单")
    args = ap.parse_args(argv)

    with io.open(args.eval_set, encoding="utf-8") as f:
        samples = json.load(f)
    md = render(samples, args.title)
    if args.out == "-":
        sys.stdout.write(md)
    else:
        with io.open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print("已生成:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
