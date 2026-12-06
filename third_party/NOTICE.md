# Third-Party Attribution & Implementation Boundary

## Upstream `loralib` Attribution

The files `third_party/loralib/__init__.py`, `third_party/loralib/layers.py`, and `third_party/loralib/utils.py` are vendored **verbatim without modification** from the official Microsoft LoRA repository at commit `c4593f060e6a368d7bb5af5273b8e42810cdef90`.

- Their Git blob SHA-1 and file SHA-256 digests match the pinned upstream commit and are recorded in [loralib_source.json](loralib_source.json).
- The original MIT license and copyright notices are preserved verbatim in [LICENSE.loralib.md](LICENSE.loralib.md) and inside the vendored source files.

### Upstream References

- Official `loralib` directory: https://github.com/microsoft/LoRA/tree/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib
- Upstream license: https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/LICENSE.md
- Hugging Face Transformers RoBERTa documentation: https://huggingface.co/docs/transformers/v4.57.3/model_doc/roberta

## Implementation Boundary & Review Status

Rather than running the legacy 2021 Transformers fork bundled in `microsoft/LoRA/examples/NLU`, our team implemented a clean training, evaluation, and replay pipeline (`src/`, `tools/`, `configs/`, `tests/`) on modern Hugging Face Transformers (`4.57.3`) that wraps RoBERTa-base attention `query` and `value` projections with the unmodified upstream `loralib.Linear`.

- `merge_weights=False` is set explicitly in `src/models.py` so frozen backbone weights can be SHA-256 audited before and after training.
- Following the upstream `loralib.Linear` implementation, matrix `A` is initialized with Kaiming uniform and matrix `B` is initialized to zero.
- All differences from the paper's setup (optimizer stack, hardware, epoch budget, batch size, sequence length, and seed aggregation) are explicitly documented as deviations in the repository documentation and final report.
- **Authorship & Student Review:** The student team directed the design and implementation of all project modules, using AI coding tools as an engineering assistant for scaffolding and checks. All three team members subsequently reviewed the codebase, verified parameter counts and frozen-backbone hashes, and independently recomputed the reported metrics (see [Team Contributions](../README.md#6-team-contributions) and [AI Usage Statement](../README.md#7-ai-usage-statement)).

---

### 中文说明摘要

`loralib/__init__.py`、`layers.py`、`utils.py` 原样保留自官方 `microsoft/LoRA`（commit `c4593f060e6a368d7bb5af5273b8e42810cdef90`），未做任何改动，原 MIT 许可证与校验值分别保存在 `LICENSE.loralib.md` 和 `loralib_source.json`。本组在现代 Transformers（`4.57.3`）上构建的训练、回读与复算代码（`src/`、`tools/`、`configs/`、`tests/`）由学生团队主导设计并辅以 AI 编程工具完成脚手架与检查，三名成员已分别完成源码核查、参数冻结核验与逐轮预测独立复算（详见根目录 [README.md](../README.md)）。
