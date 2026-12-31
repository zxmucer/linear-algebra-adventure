# -*- coding: utf-8 -*-
"""题目的统一表示与判分（支持多种题型）。

题目就是一个字典，用 "type" 字段区分题型（缺省为 choice）：

    choice  选择题：有 options 列表，answer 是正确选项的下标
                    例 {"text": "...", "options": ["A","B","C","D"], "answer": 0}
    judge   判断题：等价于只有「对 / 错」两个选项的选择题
                    例 {"type": "judge", "text": "...", "answer": 0}   # 0=对
    fill    填空题：answer 是正确答案，玩家自己输入
                    例 {"type": "fill", "text": "...", "answer": "-9"}

把这些「判分 / 显示」逻辑从界面代码里抽出来，好处：
  · 纯函数，不依赖 pygame，可以单独测试；
  · 以后再加题型，只改这个文件，界面代码不用动。
"""

T_CHOICE = "choice"
T_JUDGE = "judge"
T_FILL = "fill"

JUDGE_OPTIONS = ["对", "错"]


def qtype(q):
    """取题型，缺省是选择题。"""
    return q.get("type", T_CHOICE)


def options(q):
    """选择题/判断题的选项文本；填空题返回空列表。"""
    t = qtype(q)
    if t == T_JUDGE:
        return list(JUDGE_OPTIONS)
    if t == T_CHOICE:
        return list(q["options"])
    return []


def check(q, given):
    """判分。

    given 的含义随题型而定：
      choice / judge → 选项下标（int）
      fill           → 玩家输入的字符串
    """
    if qtype(q) == T_FILL:
        return _num_eq(given, q["answer"])
    return given == q["answer"]


def normalize_number(s):
    """归一化数字文本：去空格、统一负号、去掉多余的前导零/正号。

    这样 "−9"（题目里的减号）、"-9"（键盘减号）、" -09 " 会被认为是同一个答案。
    """
    s = str(s).strip().replace("−", "-").replace(" ", "")
    if s.startswith("+"):
        s = s[1:]
    return s


def _num_eq(a, b):
    na, nb = normalize_number(a), normalize_number(b)
    try:
        return int(na) == int(nb)
    except (TypeError, ValueError):
        return na == nb


def correct_text(q):
    """正确答案的显示文本。"""
    if qtype(q) == T_FILL:
        return str(q["answer"])
    return options(q)[q["answer"]]


def given_text(q, given):
    """把玩家的作答转成显示文本。"""
    if qtype(q) == T_FILL:
        text = str(given).strip()
        return text if text else "（未作答）"
    opts = options(q)
    try:
        return opts[int(given)]
    except (TypeError, ValueError, IndexError):
        return str(given)


def empty_answer(q):
    """该题型的「空作答」初值。"""
    return "" if qtype(q) == T_FILL else 0


def option_key(text):
    """数字/分数/纯数值矩阵按数值归一，其余按文本归一；不执行表达式。"""
    from fractions import Fraction
    import re
    text = str(text).replace('−', '-').strip()
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+)?', text):
        try:
            return 'num:' + str(Fraction(text))
        except (ValueError, ZeroDivisionError):
            pass
    if text.startswith(('|','[')):
        rows = [row.strip().strip('|[]').split() for row in text.splitlines()]
        try:
            return 'mat:' + ';'.join(','.join(str(Fraction(x)) for x in row) for row in rows)
        except (ValueError, ZeroDivisionError):
            pass
    if text.startswith('(') and text.endswith(')') and ',' in text:
        try:
            return 'vec:' + ','.join(str(Fraction(x.strip())) for x in text[1:-1].split(','))
        except (ValueError,ZeroDivisionError):
            pass
    return 'text:' + re.sub(r'\s+', '', text)


def option_signature(q):
    """忽略选项顺序；对/错属于正常题型，不当作四选一题目的重复选项组。"""
    return tuple(sorted(map(option_key, options(q)))) if qtype(q) == T_CHOICE else None
