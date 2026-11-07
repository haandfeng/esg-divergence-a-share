# 任务追踪：本地markdown

仓库没有远程，任务和说明都以markdown文件存在`.scratch/`下，和代码一起进git。

## 约定

- 每个主题一个目录：`.scratch/<主题>/`。
- 主题说明写在`.scratch/<主题>/spec.md`。
- 每个任务一个文件：`.scratch/<主题>/issues/<NN>-<名称>.md`，从`01`开始编号，不要把多个任务合在一个文件里。
- 文件开头用`Status:`行记录状态，状态名见`triage-labels.md`；用`Blocked by: NN, NN`行记录阻塞它的任务。
- 讨论和进展追加在文件末尾的`## Comments`标题下。
- 任务对应`TODO.md`里的某一项时，在文件开头注明编号，例如`TODO: B1`。任务完成后同时勾掉`TODO.md`里的那一项。

## 技能要求"发布到任务追踪"时

在`.scratch/<主题>/`下新建文件，目录不存在就先建。

## 技能要求"取出相关任务"时

读取对应路径的文件。作者通常会直接给出路径或任务编号。

## Wayfinding操作

供`/wayfinder`使用。**地图**是一个文件，每个**子任务**一个文件。

- **地图**：`.scratch/<主题>/map.md`，正文分为Notes、Decisions-so-far、Fog三部分。
- **子任务**：`.scratch/<主题>/issues/NN-<名称>.md`，从`01`开始编号，正文写要回答的问题。`Type:`行记录类型（`research`、`prototype`、`grilling`、`task`），`Status:`行记录`claimed`或`resolved`。
- **阻塞**：开头的`Blocked by: NN, NN`行。列出的文件都是`resolved`时，任务解除阻塞。
- **前沿**：在`.scratch/<主题>/issues/`里找未完成、未阻塞、未认领的文件，编号最小的优先。
- **认领**：动手前先把`Status:`改成`claimed`并保存。
- **完成**：在`## Answer`标题下写答案，把`Status:`改成`resolved`，再在`map.md`的Decisions-so-far里追加一条摘要和指向该文件的链接。
