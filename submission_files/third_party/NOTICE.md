# 第三方来源与实现边界（第二周归档副本）

> **归档说明：** `submission_files/` 为第二周 PR #5 独立 LoRA 模块验收的历史归档目录。现行主代码与最新第三方及审核说明请以仓库根目录的 [third_party/NOTICE.md](../../third_party/NOTICE.md) 和 [README.md](../../README.md) 为准。

`loralib/__init__.py`、`layers.py`、`utils.py` 原样提取自官方 Microsoft LoRA 仓库固定版本 `c4593f060e6a368d7bb5af5273b8e42810cdef90`，三个文件的 Git blob SHA 与 GitHub 该版本一致，校验值保存在 `loralib_source.json`，原 MIT 许可证保存在 `LICENSE.loralib.md` 并保留文件内版权声明。

相关来源：

- https://github.com/microsoft/LoRA/tree/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib
- https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/LICENSE.md
- https://huggingface.co/docs/transformers/v4.57.3/model_doc/roberta

本组在现代 Hugging Face Transformers 上构建的新模块与接入代码由学生团队主导设计并辅以 AI 工具编写和检查，后续已由三名小组成员完成源码审阅、参数冻结核验与逐轮预测复算（详见根目录 [README.md](../../README.md#6-team-contributions)）。
