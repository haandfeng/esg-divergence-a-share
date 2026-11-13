"""把要提交的路径的diff切成短块，供提交前的简单审查使用。

用法（在项目根目录运行）：
    uv run python .claude/skills/light-review/chunk_diff.py [--max-lines 100] <路径>...

数据含义：对给定路径取`git diff HEAD -U1`，即工作区相对上一次提交的改动。新文件要先`git add`，
否则git看不到它。只取给定路径，所以共用暂存区里别的会话的改动不会混进来。

分块规则：
- 块与块之间按种类分开，种类有测试（tests/下或文件名以test_开头）、代码（.py和.sh）、文稿（其余）。
- 每块不超过--max-lines行，含每个文件的头部行。同种类的相邻文件装进同一块；一个文件超过上限时，
  在hunk边界切开，后面的块重复文件头。
- 新文件的diff是一个全新增的hunk，在空行处切开，并改写hunk头。其他单个hunk本身超过上限的，不输出内容，
  只标出文件和hunk头，由审查者另行读取。
"""

import argparse
import subprocess
import sys
from pathlib import PurePosixPath

KIND_ORDER = ["代码", "测试", "文稿"]


def kind_of(path):
    p = PurePosixPath(path)
    if p.parts[0] == "tests" or p.name.startswith("test_"):
        return "测试"
    if p.suffix in (".py", ".sh"):
        return "代码"
    return "文稿"


def parse_files(diff_text):
    """返回[(路径, 头部行, [hunk, ...])]，hunk是以@@开头的行列表。"""
    files = []
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            path = line.split(" b/", 1)[1]
            files.append((path, [line], []))
        elif not files:
            continue
        elif line.startswith("@@"):
            files[-1][2].append([line])
        elif files[-1][2]:
            files[-1][2][-1].append(line)
        elif not line.startswith("index "):
            files[-1][1].append(line)
    return files


def split_added(hunk, room):
    """新文件的hunk全是新增行，可以在空行处切开，每段不超过room行，并改写hunk头里的起始行和行数。"""
    body = hunk[1:]
    parts, start = [], 0
    while start < len(body):
        end = min(start + room - 1, len(body))
        if end < len(body):
            blanks = [i for i in range(start + (end - start) * 2 // 3, end) if body[i] == "+"]
            if blanks:
                end = blanks[-1] + 1
        parts.append([f"@@ -0,0 +{start + 1},{end - start} @@"] + body[start:end])
        start = end
    return parts


def pack(files, max_lines):
    """把同一种类的文件装成块。块是[(路径, 头部行, [hunk, ...])]，超长hunk单独成块并带标记。"""
    chunks = []  # 每项：("正常", [条目...]) 或 ("超长", 路径, hunk头, 行数)
    current, size = [], 0

    def close():
        nonlocal current, size
        if current:
            chunks.append(("正常", current))
        current, size = [], 0

    for path, header, hunks in files:
        pieces = []
        for hunk in hunks or [[]]:
            if hunk and len(header) + len(hunk) > max_lines and hunk[0].startswith("@@ -0,0 "):
                pieces += split_added(hunk, max_lines - len(header))
            else:
                pieces.append(hunk)
        for hunk in pieces:
            if len(header) + len(hunk) > max_lines:
                close()
                chunks.append(("超长", path, hunk[0] if hunk else "", len(hunk)))
                continue
            same_file = current and current[-1][0] == path
            cost = len(hunk) + (0 if same_file else len(header))
            if size + cost > max_lines:
                close()
                same_file, cost = False, len(hunk) + len(header)
            if same_file:
                current[-1][2].append(hunk)
            else:
                current.append((path, header, [hunk] if hunk else []))
            size += cost
    close()
    return chunks


def render(entries):
    lines = []
    for _, header, hunks in entries:
        lines += header
        for hunk in hunks:
            lines += hunk
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-lines", type=int, default=100)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    if args.max_lines < 20:
        sys.exit("--max-lines至少20，否则文件头就占满一块")

    # core.quotePath=false让中文文件名原样出现在diff头里，否则git会把它转成带引号的八进制转义。
    out = subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "HEAD", "-U1", "--", *args.paths],
        capture_output=True, text=True, check=True,
    ).stdout
    by_kind = {k: [] for k in KIND_ORDER}
    for f in parse_files(out):
        by_kind[kind_of(f[0])].append(f)

    labelled = [(k, c) for k in KIND_ORDER for c in pack(by_kind[k], args.max_lines)]
    if not labelled:
        sys.exit("所给路径相对HEAD没有改动：新文件是否忘了git add？")
    total = len(labelled)
    for i, (kind, chunk) in enumerate(labelled, 1):
        if chunk[0] == "超长":
            _, path, hunk_head, n = chunk
            print(f"=== 块{i}/{total}：{kind}，超长，不输出内容，交sonnet：{path} {hunk_head}（{n}行）===")
            continue
        lines = render(chunk[1])
        print(f"=== 块{i}/{total}：{kind}，{len(lines)}行 ===")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
