# 用本地小语言模型背一本书

这是一个本地运行的背书工具。它做三件事：

1. 把一本已经处理好换行的电子书解析成句子，并在这些句子上从零训练一个小型 GPT；
2. 用「中心度 + 关键词密度 + 新颖度 + 位置先验」四个特征给每句可训练的句子计算重要性，并排出少重复的学习顺序；
3. 通过挖空（填空题 / 选择题）帮助记忆书中内容，背后是 FastAPI，前端是一个单文件 HTML 应用。

整个项目离线运行，不需要 GPU，也不调用任何外部模型接口。

## 快速开始

环境：Windows + PowerShell 5.1，Python 3.14.6，训练使用 CPU。本项目使用虚拟环境 `.venv`。

```powershell
# 如尚未创建虚拟环境
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 如果 venv 自带的旧 pip 查不到包，先升级 pip
python -m pip --python .\.venv\Scripts\python.exe install --upgrade pip
```

需要把原始书籍放在工作区根目录的 `book_processed.txt`（约 72 万字节，`data/section_overrides.json` 中记录了 56 处“第X节”标题的长度标注，`data/line_fixes.json` 记录了 1 处上游换行错位）。然后按顺序运行：

```powershell
# 1. 清洗、分句并生成 data/sentences.json 与 models/tokenizer.json
.\.venv\Scripts\python.exe -m backend.prepare

# 2. 训练 TinyGPT，写出 models/tinygpt.pt 与 models/train_log.jsonl
.\.venv\Scripts\python.exe -m backend.train

# 3. 计算句子重要性，写出 data/importance.json 与 data/idf.json
.\.venv\Scripts\python.exe -m backend.importance

# 4. 启动服务，浏览器打开 http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m backend.app
# 或者
.\run.ps1
# 或者
.\run.bat
```

`backend.prepare` 只依赖 `book_processed.txt` 和 `data/section_overrides.json`；`backend.importance` 检测到模型权重时会用语言模型计算新颖度，检测不到时会自动退化为其余三个特征（也可显式加 `--no-lm`）。

## 使用方法

打开首页后有三个页签：

- **复习**：按当前设置出一轮题。每题在句子中挖掉若干实词，输入答案或从下拉框选择，点击「检查」判题；答错会显示正确答案，并给出语言模型对“你的填法与原文哪个更自然”的判断提示。判题后可用「忘了 / 勉强 / 记得 / 很熟」评分，评分后自动进入下一题。
  - 难度：简单（挖约 20% 实词，最多 2 空，提示首字）、中等（约 30%，最多 4 空）、困难（约 50%，最多 8 空）。
  - 模式：输入 / 选择。选择题的干扰项取同词性、长度相近的词，并用语言模型挑出填进去最通顺的三个。
  - 「忘了」会把这句安排到 10 分钟后复习，同时在前端当前这一轮的末尾再追加一次，让它在本轮重现。
  - 一轮结束后可按「再来一轮」继续。
- **浏览**：按学习顺序 / 重要性 / 书本顺序浏览全书句子，可按章节、状态筛选和搜索；点击句子可展开四个重要性特征、学习排名、所属章节和相邻句。
- **设置**：调整难度、题型、题量、出题顺序，并查看语言模型、重要性的权重与说明。设置保存在浏览器 localStorage。

复习进度保存在 `data/progress.json`，页面「重新加载数据」会重新读取数据文件，设置页可以清空进度。

## 数据与解析

### 输入

`book_processed.txt` 是处理过换行的书本正文（1249 行）。书的结构比较复杂：一行一段且段内多句，约 2% 的行会在句子中间硬断开；章标题、小节标题独立成行；节标题（`第X节`）、栏目名（`学习要点` / `本章小结` / `课后思考`）、结语等与正文粘在同一行且没有分隔符；引语出处（`——习近平……（日期）`）会粘在相邻段落或标题上；个别引文插在句子中间；少数列表被压平成一行；另有 1 处上游换行把副标题末字排到了下一行行首。

### 解析流程（`backend/prepare.py`）

处理顺序：

1. 按 `data/line_fixes.json` 修正原始换行错位，再去掉行内引文和脚注号；
2. `split_glued` 拆开粘在行中的章/节标题与栏目名（`学习要点` / `本章小结` / `课后思考` 较独特，不要求前面是句末标点；`结语` 仍要求前面是句末标点，避免误切正文里的“导论、结语”），并去掉页码；
3. `peel` 剥掉行首的引语出处、栏目名、章/节标题、编号条目；
4. 合并句中断开的行；
5. 去掉段内引语出处（本书中 `——` 开头的引语出处，不再要求前面必须是句末标点）；
6. 分句；超过 120 字的句子按分号、逗号再切；
7. 标注类别并过滤。

句子类别：

| 类别 | 说明 | 可训练 | 可挖空 |
| --- | --- | --- | --- |
| `body` | 正文句子 | 是 | 是 |
| `summary` | 本章小结条目 | 是 | 是 |
| `keypoint` | 学习要点条目 | 是 | 是 |
| `heading` | 章、节、小节标题 | 否 | 否 |
| `question` | 课后思考题 | 否 | 否 |
| `source` | 引语出处 | 否 | 否 |
| `list` | 被压平的列表 | 否 | 否 |
| `fragment` | 残片（短于 40–45 字的无标点残句、被标题打断的残片等） | 否 | 否 |
| `damaged` | 引号/书名号不配对等原书损坏句 | 否 | 否 |

`data/section_overrides.json` 保存了 56 行“第X节”标题的长度标注；`data/line_fixes.json` 保存了 1 处上游换行错位修正（只记录行号和移动字数，不保存正文）。两者都是复现分句结果所必需的输入，因此提交到仓库；`book_processed.txt` 和生成的数据文件不提交。

### 当前解析结果

修复解析器并补齐 5 条节标题标注后，`backend.prepare` 的输出：

```
lines=1249 joined=22 paragraphs=920 items=4507 trainable=4143 chars=232815
len={min: 6, p50: 51, p95: 111, max: 160}
kinds={heading: 291, body: 4017, keypoint: 63, source: 34, fragment: 4, summary: 63, question: 32, list: 2, damaged: 1}
sections_without_title=0
vocab=2238 tokens=232239
```

其中不可训练条目：`list` 2 条（原书第 322、772 行）、`fragment` 4 条（第 69、843、1026、1204 行）、`damaged` 1 条（原书第 530 行）。第 672 行的“课后思考 / 本章小结”粘连已拆开，其后 5 条均进入 `summary`；第 1026 行章标题尾部的 4 字重复残片标为 `fragment`，`学习要点` 后的编号条目正常进入 `keypoint`；`question` 块中没有可训练条目。

## 小语言模型（`backend/model.py`、`backend/train.py`）

### 分词器

`backend/tokenizer.py` 是逐字 tokenizer：汉字逐字成 token，拉丁词和数字串各成一个 token，标点逐个成 token，另有 `<pad>`、`<bos>`、`<eos>`。词表共 2238 个 token。

### 模型结构

`TinyGPT` 采用 GPT-2 结构：Pre-LN Transformer、因果自注意力、词嵌入与输出层共享权重，支持左侧补齐的 `pad_mask`。默认参数：

- 4 层、6 头、192 维、上下文长度 128、dropout 0.15
- 参数量 2,234,112
- batch 16、AdamW 学习率 1e-3 余弦退火到 1e-4、weight decay 0.1、warmup 60 步
- 验证集按章留出（随机 18% 的章，实际为第 4、13、14 章），用验证损失早停（patience 6），最多 30 分钟

语料格式为 `<bos> 句子 <eos> <bos> 句子 <eos> ...`，只用可训练句子（`body` / `summary` / `keypoint`），标题、思考题、出处等不进语料。评分时在“上文 + `<eos>`”后固定插入 `<bos>`，与训练分布一致。

### 训练结果

最终重训结果（日志在 `models/train_log.jsonl`）：最佳验证损失 **3.7272**、验证困惑度 **41.6**，出现在第 14 轮；共训练 20 轮，第 21 轮触发早停，用时 **13.3 分钟**。训练集 206,962 token，验证集 33,563 token，验证章为第 4、13、14 章。

模型在应用中有三处用途：重要性中的“新颖度”特征、选择题干扰项排序、答错时比较“你的填法 vs 原文”的自然程度。

## 句子重要性方法（`backend/importance.py`）

目标是给每句**可训练句子**（`body` / `summary` / `keypoint`，共 4143 句）一个 `[0, 1]` 的“值得背的程度”，并排出覆盖这些句子、少重复的学习顺序。标题、引语出处、思考题、残片等不可训练条目只作为解析上下文，不参与重要性排名，也不进入 MMR。默认权重：

```
score = 0.35 * P(中心度)
      + 0.25 * P(关键词密度)
      + 0.30 * P(新颖度)
      + 0.10 * P(位置先验)
```

其中 `P(·)` 表示对参与打分的全部可训练句子做百分位归一化（0~1，并列取平均秩），因此四个量纲不同的特征可以直接相加，且对离群值稳健。

四个特征的定义：

1. **中心度（centrality，权重 0.35）**：用 TF-IDF 向量表示每句，计算句间余弦相似度，每句保留相似度最高的 30 个邻居并对称化；在这张图上跑 TextRank（PageRank，阻尼 0.85，最多 60 次迭代，收敛阈值 1e-7），把结果 min-max 归一化到 `[0, 1]`。它衡量这句话与全书其它句子的用词重合程度，反复被提到的概念所在的句子得分高。
2. **关键词密度（term_weight，权重 0.25）**：对 jieba 分出的实词，取句内不同词的 IDF 之和，除以 `sqrt(词数 + 1)`。IDF 为句子级平滑 IDF：`idf(w) = ln((N + 1) / (df(w) + 1)) + 1`。它偏向信息密集、套话少的句子，同时用 `sqrt(词数 + 1)` 抵消长句的优势。
3. **新颖度（novelty，权重 0.30）**：对每句，取同一章中它前面最近的 3 个可训练句子拼成上文，让语言模型逐 token 计算平均负对数似然（NLL）。给定上文后越难猜的句子，平均 NLL 越大、信息量越高。NLL 再经百分位归一化。没有模型时该特征缺省，其余权重按比例归一化。
4. **位置先验（position，权重 0.10）**：段落首句 1.0、末句 0.6、中间 0.3，随后同样做百分位归一化。

加权求和后还有两步修正：

- **长度系数**：不足 10 字 ×0.6（防止短残句靠 IDF 刷分），超过 160 字 ×0.85；
- **结构加分**：`summary`（本章小结）+0.12，`keypoint`（学习要点）+0.08；
- 最后截断到 `[0, 1]`。

### 学习顺序

用 MMR（最大边际相关性）贪心排序：每次从未选句子中选

```
score_i * (1 - 0.7 * 与已选句的最大相似度)
```

最大的那句。相似度沿用上述 TF-IDF 余弦相似度图。这样高分句优先，同时避免连续出现内容重复的句子。`importance.json` 中每句可训练句子记录 `score`、`study_rank`（从 0 开始）、四个归一化特征、`mean_nll`、`self_info`、`max_sim`、`most_similar` 等；`idf.json` 记录 `idf`、`df`、`tf`。

## 挖空与判题（`backend/cloze.py`）

候选词是句内长度至少 2 的实词。每个词的关键度：

```
(0.35 + 0.65 × 归一化 IDF) × (0.4 + 0.6 × 意外程度) × 长度系数 × 常用度
```

- **意外程度**：用上下文语言模型 NLL 衡量候选词处在该位置有多意外（归一化后使用）；
- **长度系数**：长词比单字更适合挖空；
- **常用度**：全书只出现一两次的生僻词降权；
- 难度按候选实词比例选空，并限制 `1–2 / 1–4 / 2–8` 个空；简单难度额外显示首字提示。

选择题干扰项：同词性、长度相近、未出现在句中的词作为候选池，用语言模型比较填入该空后上下文的通顺程度，选最通顺的三个，且保证有唯一正确答案。

判题：`normalize_answer` 先做 NFKC 全角转半角，去掉空白和标点，拉丁字母转小写，再与原文精确比较；同时返回字符串相似度。答错时，若语言模型认为“你的填法”在上下文中的平均 NLL 与原文相差不超过 1.0，会提示“模型觉得你的填法也说得通”。题目 key 固定为 `句子ID|难度|模式|空数`，同一参数总是生成同一道题。

## 复习调度（`backend/review.py`）

采用 SM-2 变体：评分 `again / hard / good / easy` 更新每张卡的 ease、间隔和到期时间。由于间隔使用更新前的 ease，同一张卡第一次 `good` 和 `hard` 间隔相同；`again` 后卡片 10 分钟才到期，前端则在当前轮末尾再追加一次实现本轮重现。

## HTTP API（`backend/app.py`）

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 单文件前端 |
| GET | `/api/health` | 服务、模型、数据就绪状态 |
| GET | `/api/book` | 书籍统计、章节、模型与权重信息、进度 |
| GET | `/api/sentences` | 句子列表（order、chapter、q、status、limit、offset） |
| GET | `/api/sentences/{id}` | 句子详情与重要性特征 |
| POST | `/api/cloze` | 出一组挖空题（sentence_ids、difficulty、mode、n_blanks） |
| POST | `/api/cloze/check` | 判题（key、answers） |
| GET | `/api/queue` | 取一轮题（limit、order；到期复习优先，再补新句） |
| POST | `/api/review` | 提交评分（sentence_id、quality） |
| GET | `/api/progress` | 复习进度 |
| POST | `/api/progress/reset` | 清空复习进度 |
| POST | `/api/reload` | 重新加载数据文件 |

路径可用环境变量覆盖：`BOOK_PATH`、`DATA_DIR`、`MODEL_DIR`；测试时 `tests/conftest.py` 会指向临时目录。

## 测试与验证

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

当前 50 个测试全部通过（`test_tokenizer.py`、`test_model.py`、`test_prepare.py`、`test_importance.py`、`test_cloze.py`、`test_review.py`、`test_api.py`）。

已完成的验证：

- `backend.prepare` 连续运行两次，`data/sentences.json` 和 `models/tokenizer.json` 的 SHA256 均不变；输出为 `items=4507 trainable=4143 chars=232815`，词表 2238、token 232,239；
- 解析器 5 个缺陷逐项修复，补齐 5 条节标题长度标注（共 56 条），并把原书第 1003/1004 行之间的换行错位移回（`data/line_fixes.json`，只记录行号和移动字数，不改输入书）。子代理抽查了随机 10 条可训练正文句、全部 7 条 `list/fragment/damaged`、`questions` 块、`学习要点`/`本章小结` 粘连行、5 个节标题标注，以及换行错位修复；未发现新的误判。原书第 322–334 行的编号条目每条独立成行，按设计保留为 `body`（只有被压平成一段的列表才归入 `list`）；
- 修复解析器后用最终语料重训：最佳验证损失 3.7272（困惑度 41.6，第 14 轮），20 轮早停，13.3 分钟；
- 重训后运行 `backend.importance`，`importance.json` 只包含 4143 条可训练句且全部有 `novelty`；子代理复查了修复后的前 10/后 10 与 MMR 学习顺序：前 20 全部可训练（19 条 `body` + 1 条 `summary`），无短残句、问句或重复，前 10 均为强军、国家安全、法治等章节的核心论断；`id3543` 已完整（98 字，以“新的征程上”开头）；MMR 前 15 覆盖 8 个章节、相邻句相似度 0.03–0.12、无完全重复；后 10 为 7–13 字的低信息口号/答句，作为“最不重要”合理；
- 启动真实服务后，`scripts/smoke_test.py` 对 `/api/health`、`/api/book`、`/api/sentences`、`/api/cloze`、`/api/cloze/check`、`/api/queue`、`/api/review` 的 56 项检查全部通过；无头 Chrome 实际点击前端完成“出题 → 作答 → 判题 → 看答案 → 评分 → 下一题 → 新轮 → 浏览 → 单句练习 → 设置”的 27 项检查全部通过，0 个控制台错误、0 个页面异常。

尚未验证/已知限制：

- 未在 GPU 上训练；CPU 训练一次约 12–15 分钟；
- 没有做真实用户长期记忆效果评估，重要性排序与挖空质量仅做了抽样人工检查；
- `body` 中仍有少量非自足句型：14 条以问号结尾且同句无答案的可训练句、184 条短于 15 字的句子、3 组完全重复文本（共 6 条）。它们的学习顺序排名都靠后（前 15 未受影响），本次未改动解析类别，也未在 importance 中去重或过滤问句；
- 分数排序的前列集中在第 13、14 章（前 10 有 7 条第 14 章，前 20 有 18 条第 13/14 章）；MMR 前 15 覆盖 8 章但未设置章节配额，如需更均衡可按章归一化或加配额；
- 界面主要按桌面浏览器设计，未专门适配手机窄屏。
