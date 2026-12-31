"""练习一轮或批量校验题库。示例不读取游戏存档。"""
import argparse
from collections import Counter
import random

from game import question
from game.question_templates import TEMPLATES, make
from tools.audit_question_math import verify


def generate(template):
    item = make(template.kp, template.id)
    verify(item)
    return item


def audit(rounds):
    counts = Counter()
    judgments = {}
    for template in TEMPLATES:
        for _ in range(rounds):
            item = generate(template)
            kind = question.qtype(item)
            counts[kind] += 1
            if kind == question.T_JUDGE:
                judgments.setdefault(template.id, set()).add(item["answer"])
    print(f"已校验 {len(TEMPLATES)} 个模板，共 {sum(counts.values()):,} 道题。")
    print("题型统计", dict(counts))
    fixed = [key for key, outcomes in judgments.items() if len(outcomes) < 2]
    print(f"本轮样本中有正反两种答案的判断题模板：{len(judgments)-len(fixed)}/{len(judgments)}")
    if fixed:
        print("本轮只出现一种答案，可增加抽样次数复查：", ", ".join(fixed))


def play():
    score = 0
    for i, template in enumerate(random.sample(TEMPLATES, 5), 1):
        item = generate(template)
        print(f"\n第 {i} 题 · {template.title}\n{item['text']}")
        choices = question.options(item)
        for j, label in enumerate(choices, 1):
            print(f"{j}. {label}")
        while True:
            raw = input("输入选项序号或填空答案，q 退出 > ").strip()
            if raw.lower() == "q":
                return
            if not choices and raw:
                given = raw
                break
            if choices and raw in map(str, range(1, len(choices) + 1)):
                given = int(raw) - 1
                break
            print("请填写答案或输入有效序号。")
        correct = question.check(item, given)
        score += int(correct)
        print("正确！" if correct else "正确答案：" + str(question.correct_text(item)))
        print(item["explain"])
    print(f"得分 {score}/5", "过关！" if score >= 4 else "再试一次吧。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=int, metavar="N", help="每个模板抽取 N 道题")
    parser.add_argument("--seed", type=int, help="固定随机种子")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请使用默认 Python 模式，校验依赖 assert。")
    random.seed(args.seed)
    if args.audit is None:
        play()
    elif args.audit > 0:
        audit(args.audit)
    else:
        parser.error("抽样次数须为正整数")
