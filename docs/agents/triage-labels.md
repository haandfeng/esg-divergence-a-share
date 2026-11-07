# 任务状态标签

技能用五种标准状态描述任务。这个仓库沿用默认名称，写在任务文件开头的`Status:`行里。

| 技能中的状态 | 本仓库的写法 | 含义 |
|---|---|---|
| `needs-triage` | `needs-triage` | 作者还没有评估 |
| `needs-info` | `needs-info` | 等作者补充信息 |
| `ready-for-agent` | `ready-for-agent` | 要求已经写清，代理可以独立完成 |
| `ready-for-human` | `ready-for-human` | 需要作者本人完成，例如运行斜杠命令或做研究设计决定 |
| `wontfix` | `wontfix` | 不做 |

技能提到某种状态时（例如"标为可交给代理"），用上表第二列的写法。
