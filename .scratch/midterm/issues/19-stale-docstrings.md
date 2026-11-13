# 19: 清掉过期的状态文字

**TODO:** A8

**What to build:** 两处文档字符串还写着季度财报没下完时的状态，现在财报已取齐，说法已不成立。`CODING_STANDARDS.md`第4条已经规定这类状态不写进脚本，这里只需把现存的改掉，不加新规则。

**Blocked by:** 无

**Status:** ready-for-agent

- [ ] `code/dataset.py`文档字符串里`available_factors`一条（“季度财报下载完之前，成长和杠杆因子缺失太多，暂不纳入”），改成按事实的描述：缺失率不超过`MAX_MISSING`的传统因子才纳入，规则只看数据是否取到，与因子表现无关
- [ ] `code/run_factor_tests.py`文档字符串第11行（“季度财务数据下载完之前，成长和杠杆因子会被跳过”）同样改掉，保留“缺失率超过30%的因子暂不纳入，运行时会列出”
- [ ] 只改文字，不改任何逻辑；`uv run pytest -q`仍然全部通过
- [ ] `build_panel.py`和`check_data.py`里关于`--skip-financials`的说明描述的是一个条件选项，不属于过期状态，不要改

## Comments

来源：任务11的复盘（2026-11-13）。不写关键词扫描检查：过期说法的措辞五花八门，词表很快失效。
