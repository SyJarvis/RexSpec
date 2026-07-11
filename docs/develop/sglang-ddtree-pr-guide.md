# SGLang DDTree PR 提交流程

本文档用于把当前 `lib/sglang` 里的 DDTree 实现整理成一个可提交到
`sgl-project/sglang` 的 Pull Request。目标是只提交 DDTree 相关内容，
不要把 JetSpec / TreeFlash 一起带进同一个 PR。

参考对象：

- SGLang 官方贡献指南：https://docs.sglang.io/docs/developer_guide/contribution_guide
- 可参考的 PR 写法：https://github.com/sgl-project/sglang/pull/29938

## 当前本地提交

当前 `lib/sglang` 的 `develop` 分支相对 `main` 多出这些提交：

```text
807ab0e47 feat(speculative): add ddtree triton_ops
3701c9524 feat(speculative): add treeflash
abe436d85 feat(speculative): add jetspec
3386c7771 feat(speculative): add ddtree method
```

DDTree PR 应该只包含：

```text
3386c7771 feat(speculative): add ddtree method
807ab0e47 feat(speculative): add ddtree triton_ops
```

不要包含：

```text
abe436d85 feat(speculative): add jetspec
3701c9524 feat(speculative): add treeflash
```

## 1. 准备官方上游 remote

```bash
cd /Users/Apple/workspace/RexSpec/lib/sglang

git remote add upstream https://github.com/sgl-project/sglang.git
git fetch upstream
```

如果已经添加过 `upstream`，直接执行：

```bash
git fetch upstream
```

确认 remote：

```bash
git remote -v
```

应该能看到：

```text
origin    https://github.com/SyJarvis/sglang.git
upstream  https://github.com/sgl-project/sglang.git
```

## 2. 从官方 main 新建干净分支

不要直接在 `develop` 上开 PR。新建一个只包含 DDTree 的分支：

```bash
git checkout -b feat/dflash-ddtree upstream/main
```

## 3. 挑选 DDTree 提交

先 cherry-pick DDTree 核心实现：

```bash
git cherry-pick 3386c7771
```

再 cherry-pick DDTree Triton 算子优化：

```bash
git cherry-pick 807ab0e47
```

如果第二个提交因为中间的 JetSpec/TreeFlash refactor 产生冲突，不要把
`abe436d85` 或 `3701c9524` 整个带进来。只手动保留 DDTree 相关改动：

- `python/sglang/srt/speculative/dflash_ddtree_info.py`
- `python/sglang/srt/speculative/dflash_ddtree_utils.py`
- `python/sglang/srt/speculative/dflash_ddtree_worker.py`
- `python/sglang/srt/speculative/triton_ops/ddtree.py`
- DDTree 必需的 `spec_info.py` / `server_args.py` / `speculative_hook.py` 接线
- DDTree 必需的 hybrid backend / cuda graph 接线

冲突解决后执行：

```bash
git status
git add <resolved-files>
git cherry-pick --continue
```

最后确认分支里只有 DDTree 相关提交：

```bash
git log --oneline upstream/main..HEAD
git diff --stat upstream/main..HEAD
```

## 4. 本地格式化与检查

SGLang 使用 `pre-commit`。提交 PR 前至少跑：

```bash
pip3 install pre-commit
pre-commit install
pre-commit run --all-files
```

如果 `pre-commit` 自动修改了文件：

```bash
git status
git add <modified-files>
git commit --amend --no-edit
```

## 5. 本地测试建议

DDTree 是 speculative decoding runtime 变更，至少建议跑相关 spec 测试。
如果本地 GPU 环境不足，要在 PR 里明确说明未跑原因。

```bash
python3 test/registered/spec/dflash/test_dflash.py
```

如果新增 DDTree 专门测试，建议放在：

```text
test/registered/spec/
```

测试文件需要注册 CI，例如：

```python
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b", runner_config="1-gpu-small")
```

如果改动会影响生成结果或采样语义，补充准确性验证，例如 GSM8K sanity：

```bash
python3 -m sglang.launch_server --model <target-model>
python3 -m sglang.test.few_shot_gsm8k --num-questions 200
```

## 6. 推送到你的 fork

```bash
git push origin feat/dflash-ddtree
```

然后在 GitHub 打开 PR：

```text
base repository: sgl-project/sglang
base branch: main
head repository: SyJarvis/sglang
compare branch: feat/dflash-ddtree
```

## 7. PR 标题建议

```text
[Spec] Add DFlash DDTree speculative decoding
```

如果更强调算子优化，可以写：

```text
[Spec] Add DFlash DDTree decoding with Triton accept kernel
```

## 8. PR 描述模板

参考 PR #29938 的结构，建议用下面这份：

```markdown
## Summary

This PR adds DFlash DDTree speculative decoding.

- Add `DFLASH_DDTREE` as a speculative decoding algorithm.
- Add tree-shaped DFlash verification with a fixed padded verify width.
- Add DDTree verify metadata, tree-building utilities, and worker integration.
- Add a Triton accept kernel for the DDTree verification path.
- Wire DDTree into server args, speculative algorithm dispatch, CUDA graph metadata, and hybrid backend retrieve tensors.

## Motivation

Linear DFlash verifies a single chain of draft tokens. DDTree extends DFlash to verify a tree of candidates in one target forward pass, allowing the verifier to accept a root-to-leaf path instead of only a linear prefix.

The Triton accept kernel removes Python-side per-token accept traversal from the hot path and reduces allocation/CPU overhead in DDTree decode.

## Implementation

- `arg_groups/speculative_hook.py`
  - Adds startup validation for `DFLASH_DDTREE`.
  - Requires `--speculative-dflash-tree-budget`.
  - Enforces `--speculative-num-draft-tokens == 1 + --speculative-dflash-tree-budget`.

- `server_args.py` / `spec_info.py`
  - Registers `DFLASH_DDTREE` as a built-in speculative algorithm.

- `dflash_ddtree_worker.py`
  - Builds top-k draft candidates from the DFlash draft hidden states.
  - Constructs a padded DDTree verify layout.
  - Runs tree-shaped target verification.
  - Commits accepted root-to-leaf paths back into target and draft state.

- `dflash_ddtree_info.py`
  - Carries DDTree verify tensors, visibility masks, retrieve metadata, and accept buffers.

- `dflash_ddtree_utils.py`
  - Adds DDTree tree-building and padding utilities.

- `triton_ops/ddtree.py`
  - Adds a Triton kernel for contiguous DDTree accept traversal.

- Hybrid backend integration
  - Passes `retrieve_next_token` and `retrieve_next_sibling` metadata for hybrid target verification.

## Validation

Please replace this section with the actual local results before opening the PR.

### Functional

```text
python3 test/registered/spec/dflash/test_dflash.py
```

### DDTree launch smoke test

```bash
python3 -m sglang.launch_server \
  --model-path <target-model> \
  --trust-remote-code \
  --speculative-algorithm DFLASH_DDTREE \
  --speculative-draft-model-path <dflash-draft-model> \
  --speculative-num-draft-tokens 16 \
  --speculative-dflash-tree-budget 15 \
  --disable-overlap-schedule
```

### Performance

Add benchmark numbers here if available.

| mode | dataset | output_tps | accept_len | notes |
| --- | --- | ---: | ---: | --- |
| DFLASH | <dataset> | <value> | <value> | baseline |
| DFLASH_DDTREE | <dataset> | <value> | <value> | this PR |

## Notes

- DDTree currently uses a fixed padded verify width.
- `--speculative-num-draft-tokens` must equal `1 + --speculative-dflash-tree-budget`.
- This PR intentionally does not include JetSpec or TreeFlash.
```

## 9. CI 与 review 注意事项

SGLang CI 资源有限。官方贡献指南说明：PR 通常需要 `run-ci` label 才会跑完整 CI。
新贡献者可能不能自己触发全部 CI，需要 maintainer 或有权限的 reviewer 帮忙。

常见命令：

```text
/tag-and-rerun-ci
/rerun-failed-ci
/rerun-stage <stage-name>
/rerun-test <test-spec>
```

作为 PR 作者，你可以在失败后使用 `/rerun-failed-ci` 重跑失败项。没有权限触发
完整 CI 时，在 PR 里礼貌说明已完成的本地验证，并请求 maintainer 触发 CI。

## 10. 提交前自检清单

- [ ] PR 分支从 `upstream/main` 创建。
- [ ] PR 只包含 DDTree 相关提交。
- [ ] `git diff --stat upstream/main..HEAD` 中没有 TreeFlash / JetSpec 文件。
- [ ] `pre-commit run --all-files` 已通过，或失败原因已记录。
- [ ] 相关 spec 测试已通过，或本地资源不足原因已记录。
- [ ] PR 描述包含 Summary / Motivation / Implementation / Validation / Notes。
- [ ] Validation 中写了实际命令和结果，不留占位符。
