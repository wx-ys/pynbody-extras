# TASK-0004 · Progress / 进度

## 2026-12-12 · Baseline

The original checkout retained 120 local file changes above 244b2af. Compared all paths and ordered added/deleted lines with GitHub merge 659bb75. Local baseline 530e160 is an isolated mirror, excluded from the implementation range. The original Git metadata is read-only. Use only commits after local/pr61-baseline for integration.

工作树以本地文件镜像为基线。合入时只取基线之后的提交。原工作区保持不动。

## 2026-12-12 · Selection replay

Two failing decode-count cases. One untracked load now reads the spec once (was twice). A tracked run reads three times (was four), preserving fresh preflight, begin and finish validation. Both reuse the validated pair within one read. No cross-transaction cache. Checked all get_selection callers and detached-object behavior. The four ORM and selection suites passed 166 non-data tests.

同一次查询保留已验证的定义和行，独立事务仍各自校验。普通加载解码两次降至一次，记录 Run 时四次降至三次。
