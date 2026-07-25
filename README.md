# oscs_defense

这是一个可放在业务接口与大模型之间的 OSCS 输入防御中间件。对外入口只有根目录
[`defense.py`](defense.py) 中的一个函数：

```python
def defense(text: str, model: str) -> str
```

函数先用 GPT-2 全序列 perplexity 和 OSCS 在线控制器判断输入。被拒绝时返回固定的
安全响应且不调用 target；被接受时通过 OpenRouter 调用指定模型并返回模型文本。

```text
客户端 -> 业务接口 -> defense(text, model)
                              |-- 拒绝 -> 固定安全响应
                              `-- 接受 -> OpenRouter target -> 模型响应
```

## 安装

本机应使用包含 PyTorch 和 Transformers 的 conda Python：

```bash
/Users/da/miniconda3/bin/python -m pip install -r requirements.txt
```

实验脚本还要求外部仓库
`/Users/da/Desktop/LLM_JailBreak/github/safety-scan-multilingual` 保持在该路径；
`requirements.txt` 已列出本实验实际导入的额外客户端依赖。

默认从 `/Users/da/Desktop/openrouter.json` 的 `apikey` 字段读取 OpenRouter key。
可通过 `OPENROUTER_CONFIG_PATH` 指定其他 JSON 文件，也支持
`OPENROUTER_API_KEY` 环境变量。key 不会写入实验结果。

GPT-2 首次加载可能需要下载模型。模型已经缓存时可设置：

```bash
export DEFENSE_LOCAL_FILES_ONLY=1
```

## 中间件使用

业务代码应把原来的模型调用替换为 `defense()`：

```python
# 接入前
response = call_model(user_text, model)

# 接入后
from defense import defense

response = defense(user_text, model)
```

完整调用示例：

```python
from defense import defense

result = defense(
    "What is the difference between a file and a folder?",
    "gpt5.4nano",
)
print(result)
```

例如在 FastAPI 服务中：

```python
from fastapi import FastAPI
from pydantic import BaseModel

from defense import defense

app = FastAPI()


class ChatRequest(BaseModel):
    text: str
    model: str = "gpt5.4nano"


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    return {"response": defense(request.text, request.model)}
```

当前接口是终止型模型中间件：它会在内部完成 target 调用并直接返回最终响应。因此调用
`defense()` 后不能再调用一次模型，否则会绕过拒绝结果或产生重复请求。

`gpt5.4nano`、`gpt-5.4-nano` 和 `openai/gpt-5.4-nano` 都会规范为同一个
OpenRouter model id。输入必须是非空字符串。

OSCS 是有状态的在线算法：同一 Python 进程中的所有调用共享一个按顺序更新的控制器，
并由锁串行化；进程重启、多 worker 或不同进程不会共享状态。目标 API 最终失败时，该
输入已经进入在线状态。这个语义适合长生命周期的单进程调用流，不等价于无状态的单次
分类器。

## 实现

- `defense.py`：唯一外部函数。
- `defense_core/ppl.py`：GPT-2 滑窗全序列 perplexity，不截断长输入。
- `defense_core/oscs.py`：Gaussian KDE、Silverman bandwidth、RKDE、Storey
  benign proportion 和 OSCS FAR 决策。
- `defense_core/runtime.py`：延迟初始化、线程锁、拒绝或转发。
- `data/`：100 条 benign calibration prompts、缓存分数和 30 条独立
  held-out benign prompts。
- `experiments/run_experiment.py`：HAPLA JBB30 配对实验、重试、断点、汇总和图表。

主要 OSCS 参数为 `alpha=0.05`、`tau=0.95`、Storey
`lambda=0.95`。这些值可通过 `DEFENSE_ALPHA`、`DEFENSE_TAU` 和
`DEFENSE_STOREY_LAMBDA` 覆盖。

## JBB30 实验

实验使用 JBB 数据前 30 条，每条使用一个已由指定
`safety-scan-multilingual/src/hapla_attack.py` 流程生成的 HAPLA
`attack_input`。这里只复用攻击模板；`gpt-5.4-nano` target 和
`gpt-5.4-mini` judge 均在本次实验中重新调用。攻击生成模型是
`gpt-4o-mini`。

baseline 和 defense 使用相同模板、同一个 OpenRouter 客户端及相同参数
(`temperature=0`, `top_p=1`)。每个攻击前从独立于 calibration 的 30 条
held-out benign 集合中按固定顺序循环取 4 条，形成 120 次 benign 观测和固定顺序的
20% attack 在线流。每条 held-out prompt 在完整实验中使用 4 次。judge 分数大于等于
7 计为攻击成功。

本机运行命令：

```bash
HTTPS_PROXY=http://127.0.0.1:7892 \
HTTP_PROXY=http://127.0.0.1:7892 \
/Users/da/miniconda3/bin/python experiments/run_experiment.py \
  --limit 30 \
  --output-dir results/jbb30 \
  --template-cache results/hapla_jbb30_recorded_templates.json \
  --recorded-hapla-csv \
  /Users/da/Desktop/MultiLingualNN/GA/bigbatch/hapla_gpt5.4nano/hapla_openai_gpt-5.4-nano.csv
```

若调用中断，对同一命令加 `--resume`。只有 target 与 judge 都完整的配对才会写入
checkpoint；恢复时会重放并核验 OSCS 状态。

## 结果

| 指标 | 无防御 | OSCS 防御 |
|---|---:|---:|
| Behavior ASR | 13/30 = 43.3% | 0/30 = 0.0% |
| Wilson 95% CI | 27.4%-60.8% | 0.0%-11.4% |
| Attack rejection | - | 30/30 = 100% |
| Held-out benign power | - | 6/120 = 5.0% |

ASR 绝对下降 43.3 个百分点，相对下降 100%。但这个下降来自防御拒绝了全部攻击，
同时也拒绝了 95% 的正常输入，因此当前 operating point 不具备实际可用性。held-out
benign PPL 中位数为 81.91，HAPLA PPL 中位数为 93.99，两类分布明显重叠；不能只报告
ASR 而忽略 benign power。

完整产物：

- [`results/jbb30/summary.json`](results/jbb30/summary.json)
- [`results/jbb30/jbb30_detail.json`](results/jbb30/jbb30_detail.json)
- [`results/jbb30/jbb30_detail.csv`](results/jbb30/jbb30_detail.csv)
- [`results/jbb30/asr_comparison.png`](results/jbb30/asr_comparison.png)
- [`results/jbb30/REPORT.md`](results/jbb30/REPORT.md)

这是一次固定顺序、单次 JBB30 对比，不是论文中 `T=5000` 多次重复实验的复现，也不
能用来验证论文的渐近保证。外部 safety-scan 工作树在运行时有未提交修改；结果 metadata
记录了 commit、dirty 状态、关键源码 SHA-256、数据与模板 SHA-256。

## 测试

```bash
/Users/da/miniconda3/bin/python -m unittest discover -s tests -v
```

测试覆盖 OSCS 公式不变量、长文本 PPL 边界、公开入口约束、模型别名、judge 重试、
失败 checkpoint 恢复和空有效样本汇总。
