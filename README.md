# 用本地小语言模型背一本书

这是一个本地运行的背书工具。它做三件事：

1. 把已经处理好换行的电子书解析成句子，并在这些句子上从零训练一个小型 GPT；可以输入两本书，分别作为训练集和考题，只输入一本时同一本书同时承担两种角色；
2. 用「中心度 + 关键词密度 + 新颖度 + 位置先验」四个特征给每句可训练的句子计算重要性，并排出少重复的学习顺序；
3. 通过挖空（填空题 / 选择题）帮助记忆书中内容：既可以按 SM-2 进度「复习」，也可以在「背题」模式里随时对任意句子、任意 token 挖空练习（不记进度）。背后是 FastAPI，前端是一个单文件 HTML 应用。

应用支持用户名登录（无需密码，首次输入用户名时自动创建账号）。每个用户有独立的复习进度，进度、当前书籍和到期安排保存在本地 SQLite 数据库；可以在设置页切换已登记的不同书籍。默认书籍名为 **习概**。

整个项目离线运行，不调用任何外部模型接口。训练和推理默认自动选择 GPU（CUDA / Apple MPS），没有可用 GPU 时退回 CPU；本项目的开发与验证环境没有 GPU，实际结果由 CPU 产出。

## 快速开始

环境：Windows + PowerShell 5.1 或 Linux，Python 3.14.6。训练和推理会自动选择 CUDA、MPS 或 CPU。本项目使用虚拟环境 `.venv`。

```powershell
# 如尚未创建虚拟环境
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 如果 venv 自带的旧 pip 查不到包，先升级 pip
python -m pip --python .\.venv\Scripts\python.exe install --upgrade pip
```

如果要在 GPU 上运行，请先按 PyTorch 官方方式安装与本机 CUDA 匹配的 torch 2.14.1（与 `requirements.txt` 中固定的大版本一致即可，之后安装 requirements 时不会重复下载），再用 `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 确认。

需要把原始书籍放在工作区根目录的 `book_processed.txt`（约 72 万字节，`data/section_overrides.json` 中记录了 56 处“第X节”标题的长度标注，`data/line_fixes.json` 记录了 1 处上游换行错位）。然后按顺序运行：

```powershell
# 1. 清洗、分句并生成 data/sentences.json、data/train_sentences.json 与 models/tokenizer.json
.\.venv\Scripts\python.exe -m backend.prepare

# 2. 训练 TinyGPT，写出 models/tinygpt.pt 与 models/train_log.jsonl
.\.venv\Scripts\python.exe -m backend.train

# 3. 计算句子重要性，写出 data/importance.json 与 data/idf.json
.\.venv\Scripts\python.exe -m backend.importance

# 4. 启动服务，浏览器打开 http://127.0.0.1:8080
.\.venv\Scripts\python.exe -m backend.app
# 或者
.\run.ps1
# 或者
.\run.bat
```

默认这份 `book_processed.txt` 既是训练书也是考题书，上面三步就够了。要用一本训练、另一本出题，在 `prepare` 时多传一个 `--train-book`：

```powershell
# --book 是考题/背诵书（省略时用默认书），--train-book 是训练书
.\.venv\Scripts\python.exe -m backend.prepare --book "D:\books\exam.txt" --train-book "D:\books\train.txt"

# 之后照常训练和启动；train 会优先读取 train_sentences.json，app 与 importance 读取 sentences.json
.\.venv\Scripts\python.exe -m backend.train
.\.venv\Scripts\python.exe -m backend.importance
.\.venv\Scripts\python.exe -m backend.app
```

两本书时，`data/sentences.json` 保存**考题书**，`data/train_sentences.json` 保存**训练书**，两者分别记录 `book`（考题）、`exam_book` 和 `train_book`；`models/tokenizer.json` **只根据训练书**的可训练句子生成，模型也只用训练书训练。`backend.importance` 给考题书打重要性分；它使用训练书得到的词表和模型计算考题书的新颖度，考题书中不在训练词表里的字/词会映射为 `<unk>`，这是预期行为。只给 `--book`（或不传 `--train-book`）时两个句子文件内容一致，和旧版单书流程相同。换训练书或考题书后要重新运行相应的 `prepare → train → importance` 步骤；详细换书流程见下文“兼容其它书籍”。

Linux 上需要重新创建 Linux 版的 `.venv`（Windows 的 `.venv` 不能跨平台使用），再运行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh
# 需要修改端口时：
PORT=8000 ./run.sh
```

默认监听 `127.0.0.1:8080`，可用 `HOST` 和 `PORT` 环境变量修改监听地址和端口。

局域网或其它机器访问时，把监听地址改为 `0.0.0.0`：

```powershell
$env:HOST = "0.0.0.0"
$env:PORT = "8080"   # 可省略，默认就是 8080
.\.venv\Scripts\python.exe -m backend.app
```

Linux 下对应 `HOST=0.0.0.0 PORT=8080 ./run.sh`。监听 `0.0.0.0` 会把服务暴露给所有能访问该端口的主机，请按需配置防火墙，并注意当前服务使用 HTTP 明文传输登录凭据。

`backend.prepare` 默认只依赖 `book_processed.txt` 和 `data/section_overrides.json`；传 `--book` / `--train-book` 可以分别指定考题书和训练书。`backend.importance` 检测到模型权重时会用语言模型计算新颖度，检测不到时会自动退化为其余三个特征（也可显式加 `--no-lm`）。

## 使用方法

打开首页后有四个页签：

打开页面后先登录：只需输入用户名（1–32 个字符，不能含控制字符），不设密码；某个用户名第一次出现时会自动创建账号。登录状态保存在 HttpOnly Cookie 中，有效期 30 天，右上角可以退出。不同用户各自拥有独立的复习进度，并各自记住上次选择的书籍。

- **复习**：按当前设置出一轮题。每题在句子中挖掉若干实词，输入答案或从下拉框选择，点击「检查」判题；答错会显示正确答案，并给出语言模型对“你的填法与原文哪个更自然”的判断提示。判题后可用「忘了 / 勉强 / 记得 / 很熟」评分，评分后自动进入下一题。
  - 难度：简单（挖约 20% 实词，最多 2 空，提示首字）、中等（约 30%，最多 4 空）、困难（约 50%，最多 8 空）。
  - 模式：输入 / 选择。选择题的干扰项取同词性、长度相近的词，并用语言模型挑出填进去最通顺的三个。
  - 「忘了」会把这句安排到 10 分钟后复习，同时在前端当前这一轮的末尾再追加一次，让它在本轮重现。
  - 一轮结束后可按「再来一轮」继续。
- **背题**：不排复习计划，随时抽一句可背诵句子来背。页面把句子切成模型使用的 token，按「背题 token 重要度」用 5 档背景色着色（0 级最弱、4 级最强；标点、停用词和不可挖空 token 为 0 级且不能选中）。点击任意可选 token 选中或取消，再点「挖空所选」生成填空题；作答后可「检查」或按 Enter 判题，也可直接「看答案」，或随时点「重新选词」保留/调整空位再挖一次。支持「上一句 / 下一句 / 随机换一句」。浏览页每一句也带有「背题」按钮，可以直接跳到该句。背题模式只调用只读、出题和判题接口，**不读写复习进度、不创建复习卡，也不影响任何评分与调度**。
- **浏览**：按学习顺序 / 重要性 / 书本顺序浏览全书句子，可按章节、状态筛选和搜索；点击句子可展开四个重要性特征、学习排名、所属章节和相邻句。
- **设置**：最上面的“书籍”下拉框用于切换当前书籍（只列出已登记的书籍；缺少 `sentences.json` 的会标为不可用）；下面调整难度、题型、题量、出题顺序，并查看语言模型、重要性的权重与说明。界面设置保存在浏览器 localStorage。

## 登录、数据库与多本书

- 用户、会话、书籍注册表和复习进度保存在 `data/app.db`（SQLite，可用 `APP_DB_PATH` 环境变量覆盖）。密码为空，数据库只保存用户名、会话 token 的 SHA-256 哈希、每用户的当前书籍，以及按 `(user_id, book_id, sentence_id)` 隔离的 SM-2 进度。旧的 `data/progress.json` 不再由 Web 应用使用（`ProgressStore` 仅作为旧数据和测试兼容保留）。
- **登录不是安全认证**：任何知道用户名的人都能登录该账号。这个设计面向本机或受信任的内网使用；不要把服务直接暴露到不受信任的网络，若需要对外开放，应自行增加密码、HTTPS 和反向代理认证。
- 服务首次启动时自动把默认书籍登记为 id `xigai`、书名 `习概`，并记录当时的 `DATA_DIR` 和 `MODEL_DIR`。登记后路径保存在数据库中；同一机器上之后改环境变量不会移动已登记的书籍。
- 书籍目录会保存为相对于工作区根目录的路径（工作区外的目录仍为绝对路径）。**把整个工作区复制到另一台机器后直接启动**，旧的绝对路径会自动迁移到新工作区；默认书始终回落到新的 `DATA_DIR` / `MODEL_DIR`，其它书按旧路径的目录后缀在工作区内查找。若页面仍显示“数据缺失”，请确认被 `.gitignore` 排除的 `data/`、`models/`、`bookdata/` 也已经复制过去（每本书至少要有 `data_dir/sentences.json`，模型目录要有 `tokenizer.json`），然后重启服务；也可以用 `backend.books add` 按新路径重新登记。
- 一个服务可以管理多本书。每本书先用独立的 `DATA_DIR` / `MODEL_DIR` 跑完 `prepare → train → importance`，再登记到数据库：

```powershell
.\.venv\Scripts\python.exe -m backend.books add --name "另一本书" --data-dir "D:\bookdata\other\data" --model-dir "D:\bookdata\other\models"
# 可选 --id other-book（默认按书名生成）；列出所有书：
.\.venv\Scripts\python.exe -m backend.books list
```

  `books add` 要求数据目录已有 `sentences.json`、模型目录已有 `tokenizer.json`（模型文件可以暂时没有，此时该书以无模型模式运行）。登记后无需重启：在设置页“书籍”下拉框选择并切换即可。缺失 `sentences.json` 的书会显示为不可用，切换会被拒绝且保持原书不变。
- 进度按用户和书分别保存，切换书籍不会清空任何进度；每个用户记住自己的当前书籍。不同用户之间的进度也互不可见。浏览器里的“重新加载数据”只重载当前书；设置页的清空进度只清空当前用户的当前书。
- 删除 `data/app.db` 会同时删除所有用户和进度，并在下次启动时重新登记默认书；只想重置进度时，请在设置页使用清空按钮。

### 已接入的《思想道德与法治》

本应用已登记第二本书 **思想道德与法治**（id `sixiang`）。启动服务后，在设置页“书籍”下拉框选择它即可使用，无需重启；它使用独立的数据、词表、模型和复习进度，不影响默认书“习概”。

原始 OCR 文件 `sxddyfz.txt` 不改动。`backend.sixiang` 会核对该版本并生成只保留正文的派生文本，专用排版配置为 `profiles/sixiang.json`。从仓库根目录按以下顺序可完整重建（环境变量只在当前 PowerShell 会话生效）：

```powershell
.\.venv\Scripts\python.exe -m backend.sixiang --book sxddyfz.txt --out bookdata\sixiang\book_clean.txt

$env:DATA_DIR  = "$PWD\bookdata\sixiang\data"
$env:MODEL_DIR = "$PWD\bookdata\sixiang\models"
.\.venv\Scripts\python.exe -m backend.prepare --book bookdata\sixiang\book_clean.txt --profile profiles\sixiang.json
.\.venv\Scripts\python.exe -m backend.train --device auto
.\.venv\Scripts\python.exe -m backend.importance
```

派生文本为 1,944 行，解析出 3,337 条句子，其中 3,125 条可训练正文共 151,156 字；词表 2,482，训练 token 150,485。清洗只做有原始行号锚点的定点隔离和校订：包括重复采集页、损坏的 OCR 图表、混入句中的页眉与页码点串，以及使正文接合更完整的标题拆分；无法可靠恢复的 OCR 区域不进入训练语料。独立质检子代理已复核最终派生文本和 `sentences.json`，确认噪声不进入训练集、关键正文完整保留、未误删正常正文（PASS）。

本机已完成该书的 CPU 训练与重要度计算：模型 2,280,960 参数，验证集为留出的第 2 章，共训练 17 个 epoch 后早停，最佳验证损失 4.3377（epoch 11，验证困惑度 76.54）；重要度已覆盖全部 3,125 条可训练句子。真实 HTTP 接口也已验收：切换到 `sixiang` 后模型加载成功，健康检查报告 3,125 条句子，按学习顺序/重要度取句、搜索、普通挖空判分、随机背题及自定义挖空均正常，且背题与普通挖空不写入复习进度。

新书只需登记一次；本机 `data/app.db` 已完成登记。换一台机器或重置数据库后可执行：

```powershell
.\.venv\Scripts\python.exe -m backend.books add --id sixiang --name "思想道德与法治" --data-dir "$PWD\bookdata\sixiang\data" --model-dir "$PWD\bookdata\sixiang\models"
.\.venv\Scripts\python.exe -m backend.books list
```

## 兼容其它书籍

本仓库默认的解析规则、栏目名和正则都是围绕当前这本政治理论教材写的；换书时不要把这本书的特殊规则当成通用规则，而是写一份**书籍排版配置（profile）**。配置机制在 `backend/prepare.py` 中，已提供 `profiles/plain.json` 作为常见纯文本教材的示例。

### 处理流程

1. 先弄清楚新书的排版（不要直接把正文读进主对话，可让子代理按小片段查看）：章、节、小节、编号条目各自怎么开头；有没有“学习要点 / 本章小结 / 课后思考”等栏目名，它们分别是标题还是正文块；节标题是否与正文同一行；段落之间是否用空行分隔；脚注号、行内引文、出处和页码是什么格式；书里的引文/标题是否可能被误切成残片。
2. 复制 `profiles/plain.json` 为自己的配置，例如 `profiles/mybook.json`，只修改需要改的字段。正则写在 JSON 字符串里，反斜杠要写两次（例如 `\\d`）。加载时会校验字段名、正则语法和枚举值，写错会直接给出错误信息。
3. 建议每本书使用独立的输出目录，避免覆盖默认书的数据与模型：

```powershell
$env:BOOK_PATH = "D:\books\mybook.txt"
$env:DATA_DIR  = "D:\bookdata\mybook\data"
$env:MODEL_DIR = "D:\bookdata\mybook\models"

.\.venv\Scripts\python.exe -m backend.prepare --profile profiles\mybook.json
.\.venv\Scripts\python.exe -m backend.train --device auto
.\.venv\Scripts\python.exe -m backend.importance
```

如果训练书和考题书不是同一本，在第 3 步使用 `--book` 与 `--train-book` 分开指定（分别传入两份 profile；两个文件可以各自使用 `--profile` / `--train-profile`、`--overrides` / `--train-overrides`、`--line-fixes` / `--train-line-fixes`）。训练书只用于生成词表、训练模型和计算考题的新颖度，考题书只用于生成句子数据、重要性和页面内容。

上面的环境变量只在当前 PowerShell 会话有效；这三步必须使用同一组变量。之后按上一节执行 `backend.books add`，把新书的数据目录和模型目录登记进来，再在页面设置中切换即可，不需要让应用进程带着这组环境变量启动。也可以直接用 `--book` 指定输入书；`DATA_DIR` / `MODEL_DIR` 的覆盖关系见 `backend/config.py`。

4. 换书后必须重新运行 `prepare` → `train` → `importance`：分词器词表、模型、重要性和挖空缓存都依赖新语料。使用默认书时 `prepare` 会自动读取 `data/section_overrides.json` 和 `data/line_fixes.json`；显式指定非默认的 `--profile` 时不会自动套用这两个默认书的人工标注（需要时用 `--overrides` / `--line-fixes` 显式传；`--profile default` 与不指定等价）。训练书的标注/配置可分别用 `--train-profile`、`--train-overrides`、`--train-line-fixes` 指定，默认书作为训练书且 `--train-profile` 省略或为 `default` 时同样会自动读取默认标注。`train_sentences.json` 存在时 `backend.train` 优先读取它，`backend.importance` 和 Web 应用始终读取考题的 `sentences.json`；通过 `backend.books add` 登记的书也是如此。

### profile 字段

| 字段 | 默认值（默认书） | 说明 |
| --- | --- | --- |
| `name` | `"default"` | 配置名，会写进 `sentences.json` 的 `stats.profile` 和 prepare 输出 |
| `labels` | `{"学习要点":"keypoints","本章小结":"summary","课后思考":"questions","结语":"chapter","导论":"body"}` | 行首栏目名 → 块类型。块类型只能是 `body`、`keypoints`、`summary`、`questions`、`chapter`。栏目名后可有全角/半角冒号；`chapter` 表示开始新章并用栏目名作章标题；`keypoints`/`summary` 下的编号条目分别是 `keypoint`/`summary`，`questions` 下的编号条目是 `question`（不可训练） |
| `chapter_re` | `^第[一二三四五六七八九十百千〇零两\d]+章` | 行首章标题正则；`null` 表示不识别章标题 |
| `section_re` | `^第…节` | 行首节标题正则；`null` 关闭 |
| `subsection_re` | `^[一二三四五六七八九十百]+、` | 行首小节标题正则；`null` 关闭 |
| `item_re` | `^\d{1,2}\.(?!\d)` | 行首编号条目（匹配到的编号被剥掉，其余是条目文字）；`null` 关闭 |
| `inline_item_re` | 默认书用于识别“1. … 2. …”压平列表 | 行内编号列表正则；匹配到的整段会标为不可训练的 `list`；`null` 关闭 |
| `source_re` | 默认书 `——…（日期）` | 引语出处正则，**必须恰好有 1 个捕获组**（捕获组内容是出处文本）；`null` 关闭 |
| `section_title_mode` | `"override"` | 节标题的取法：`override` 用逐行人工标注的标题长度（默认书节标题与正文无分隔，故需标注）；`inline` 把节号后到 `title_cut_re` 之前整段当标题（适合“第X节 标题”独立成行或标题较短的书）；`none` 只拆出节号，标题文字留在正文 |
| `heading_style` | `"format"` | `format` 保留“第X章/第X节”标记并在标记后补空格；`title` 只用去掉标记后的标题文字（保留 `section` 标记本身时若标题为空会退回标记） |
| `title_cut_re` | 默认书用于在栏目名/下一个节标题处截断 | 标题截断正则；找到的第一个匹配之前算标题；`null` 表示一直取到行尾 |
| `split_glued` | `true` | 是否拆开行中粘连的标题、栏目名和行末页码。**注意：行中粘连拆分规则目前按默认书的排版硬编码**（学习要点/本章小结/课后思考/结语/第X章/节及页码）；其它书建议设为 `false`，让一行作为一段处理 |
| `blank_line_paragraphs` | `false` | 是否把空行当作段落结束并合并段内硬断行。纯文本教材通常设为 `true`；默认书一行一段，设为 `false` |
| `strip_footnotes` | `true` | 去掉 ①–⑫ 脚注号；其它书没有这类脚注可设为 `false` |
| `strip_inline_citations` | `true` | 去掉默认书格式的行内引文（`《…》…页/期。`）；其它书务必检查这个规则是否会误删正文，必要时设为 `false` |
| `initial_chapter_title` | `"导论"` | 第一个章标题出现之前的内容归到哪个初始章 |

解析器还有一些与排版无关的通用启发式：连续多行没有句末标点会合并为一段/一句；超过 120 字按分号、超过 160 字按逗号尝试切分（每部分至少 30 字）；45 字以上完全没有标点的“句子”按残片处理；引号/书名号不配对时标为 `damaged`。这些规则保证默认书的解析质量，但如果新书有大量合法的无标点长句，会被判为 `fragment`，需要在理解 `backend/prepare.py` 后调整阈值或单独扩展 profile；当前 profile 不能配置这些阈值。

### 通用解析的适用范围与限制

- 输入必须是已经处理好换行的**纯文本**；本工具不从 PDF / EPUB / DOCX 抽文字，也不自动检测排版，需要先用外部工具提取文本并尽量清理页眉、页脚和页码。
- 能通过 profile 适配的是：章/节/小节/编号条目、栏目名分块、行内列表、出处、脚注和引文、空行分段、标题展示形式。像默认书那样“节标题和正文完全无分隔、必须逐行人工标注长度”的情况需要 `section_title_mode="override"` 加标注文件，不能只靠正则猜。
- `split_glued` 的行中拆分规则是默认书专用的；更复杂的中文粘贴排版（一栏里混排多个栏目、行中页码、压平表格）可能需要改 `backend/prepare.py` 或先把文本预处理干净。
- 通用流程目前用合成样例做了单元测试（`tests/test_profile.py`），**还没有拿第二本真实电子书做过完整验证**。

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

`backend.prepare` 总会同时写出 `data/sentences.json`（考题书）与 `data/train_sentences.json`（训练书）；只输入一本书时两个文件内容相同，顶层都带 `book`、`exam_book`、`train_book` 元数据。旧目录里没有 `train_sentences.json` 时，`backend.train` 自动回退到 `sentences.json`。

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

`backend/tokenizer.py` 是逐字 tokenizer：汉字逐字成 token，拉丁词和数字串各成一个 token，标点逐个成 token，另有 `<pad>`、`<bos>`、`<eos>`。词表只由训练书的可训练句子生成（默认单书语料下共 2238 个 token）。

### 模型结构

`TinyGPT` 采用 GPT-2 结构：Pre-LN Transformer、因果自注意力、词嵌入与输出层共享权重，支持左侧补齐的 `pad_mask`。默认参数：

- 4 层、6 头、192 维、上下文长度 128、dropout 0.15
- 参数量 2,234,112
- batch 16、AdamW 学习率 1e-3 余弦退火到 1e-4、weight decay 0.1、warmup 60 步
- 验证集优先按章留出（随机 18% 的章，实际为第 4、13、14 章），用验证损失早停（patience 6），最多 30 分钟；如果书里没有至少两个可用的章，或按章划分后训练/验证流不足以组成一个块，`train.py` 会自动退化为按句子确定性抽取验证集（checkpoint 的 `meta.val_split` 记录 `chapter` / `sentence` / `sentence_fallback`）

### 计算设备与 GPU

设备解析集中在 `backend/device.py`：

- `auto`（默认）：有 CUDA 就用第一块 CUDA GPU，其次 Apple Silicon 的 MPS，最后 CPU；
- 显式写 `cuda` / `cuda:0` / `mps`：当前环境没有对应 GPU 时直接抛出错误，不会悄悄退回 CPU 让人误以为在用 GPU；`gpu` 是“优先 CUDA，否则 MPS”的别名；
- 优先级：命令行显式参数 > `MODEL_DEVICE` 环境变量 > `auto`。`MODEL_DEVICE` 对训练、重要性计算、交互式服务都生效，例如 `$env:MODEL_DEVICE = "cpu"` 可以强制走 CPU；
- 训练用 `backend.train --device cuda:0`（或 `auto`/`cpu`/`mps`）；服务启动时加载模型、`backend.importance` 的评分器都按同一套规则选设备。`/api/health` 和 `/api/book` 的 `model.device` 会显示实际设备；
- 保存 checkpoint 时权重统一转成 CPU tensor，加载时先 `map_location="cpu"` 再搬到目标设备，所以 CPU 训练出的权重可以直接在 GPU 机器上加载，GPU 训练的权重也能在 CPU 机器上加载；
- 训练用 `torch.randperm(..., device=device)`、输入块和模型在同一设备上；`LMScorer` 内部按 `self.device` 创建输入张量。

验证情况：`tests/test_device.py` 覆盖了设备解析、无 GPU 时显式请求 CUDA/MPS 报错、`MODEL_DEVICE` 环境变量、CPU 评分器；完整的 CPU 训练/评分流程已实际跑通。开发机安装的是 `torch 2.14.1+cpu` 且没有 GPU，因此**没有在真实 GPU 上跑过训练或推理**。

语料格式为 `<bos> 句子 <eos> <bos> 句子 <eos> ...`，只用可训练句子（`body` / `summary` / `keypoint`），标题、思考题、出处等不进语料。训练数据读取 `data/train_sentences.json`（没有时回退 `data/sentences.json`）。评分时在“上文 + `<eos>`”后固定插入 `<bos>`，与训练分布一致。

### 训练结果

最终重训结果（日志在 `models/train_log.jsonl`）：最佳验证损失 **3.7272**、验证困惑度 **41.6**，出现在第 14 轮；共训练 20 轮，第 21 轮触发早停，用时 **13.3 分钟**。训练集 206,962 token，验证集 33,563 token，验证章为第 4、13、14 章。

模型在应用中有三处用途：重要性中的“新颖度”特征、选择题干扰项排序、答错时比较“你的填法 vs 原文”的自然程度。

## 句子重要性方法（`backend/importance.py`）

目标是给考题书 `data/sentences.json` 中每句**可训练句子**（`body` / `summary` / `keypoint`，默认书共 4143 句）一个 `[0, 1]` 的“值得背的程度”，并排出覆盖这些句子、少重复的学习顺序。标题、引语出处、思考题、残片等不可训练条目只作为解析上下文，不参与重要性排名，也不进入 MMR。默认权重：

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

### 背题模式的 token 重要度

背题模式不沿用“按难度自动挑几个词挖空”的逻辑，而是给句子中的**每个模型 token** 标一个句内相对重要度，让用户自己决定挖哪里：

1. 用逐字 tokenizer 的 `encode_with_spans` 得到 token 的字符区间（模型存在时）；没有模型时用同一套 tokenizer 规则切分。汉字逐字、拉丁词/数字串整体成 token、标点逐 token。
2. 用 jieba 找出句内的信息词（单字实词也算，停用词、虚词和标点不算），按上面的关键度公式（IDF 归一化 × 意外程度 × 长度系数 × 常用度）给每个词打分。意外程度仍由语言模型在给定上文时的逐 token NLL 相对全句平均值归一化得到。
3. 每个 token 取与它字符区间重叠的信息词的最大关键度，再除以本句最大关键度并截断到 `[0, 1]`。因此**同一句内**颜色是相对强弱，不同句子的亮度不能直接比较。
4. 分档：0 表示没有实词重叠（标点、停用词等）；`(0, 0.4)` 为 1 档；`[0.4, 0.65)` 为 2 档；`[0.65, 0.85)` 为 3 档；`>= 0.85` 为 4 档。前端用 5 种背景色显示，3/4 档会自动选对比色文字。
5. `can_blank` 取决于规范化后是否非空：纯标点、空白不能挖空。用户可以选任意多个 token 范围，后端要求每个范围的起止点都落在 token 边界上，并把相邻/重叠范围合并；`normalize_answer` 后为空的范围会被拒绝。自定义题的 key 由 `句子ID|模式|各空起止字符区间` 组成，判题仍复用与普通挖空相同的规范化、相似度和语言模型提示逻辑。

判题：`normalize_answer` 先做 NFKC 全角转半角，去掉空白和标点，拉丁字母转小写，再与原文精确比较；同时返回字符串相似度。答错时，若语言模型认为“你的填法”在上下文中的平均 NLL 与原文相差不超过 1.0，会提示“模型觉得你的填法也说得通”。题目 key 固定为 `句子ID|难度|模式|空数`，同一参数总是生成同一道题。

## 复习调度（`backend/review.py`）

采用 SM-2 变体：评分 `again / hard / good / easy` 更新每张卡的 ease、间隔和到期时间。由于间隔使用更新前的 ease，同一张卡第一次 `good` 和 `hard` 间隔相同；`again` 后卡片 10 分钟才到期，前端则在当前轮末尾再追加一次实现本轮重现。

## HTTP API（`backend/app.py`）

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 单文件前端 |
| POST | `/api/auth/login` | 登录或自动创建用户（JSON：`{"username": "..."}`），设置会话 Cookie |
| POST | `/api/auth/logout` | 退出并删除当前会话 |
| GET | `/api/auth/me` | 当前用户及其当前书籍 |
| GET | `/api/books` | 已登记书籍列表、当前书、是否存在数据 |
| POST | `/api/books/select` | 切换当前用户的当前书（JSON：`{"book_id": "..."}`）；数据不完整返回 503 |
| GET | `/api/health` | 服务与数据就绪状态，含实际推理设备；未登录时只返回基本服务状态，登录后返回当前书和用户信息 |
| GET | `/api/book` | 当前书的统计、章节、模型与权重信息、当前用户在该书的进度；`source_book` / `train_book` 分别给出考题书与训练书来源，`model.device` 为实际推理设备 |
| GET | `/api/sentences` | 句子列表（order、chapter、q、status、limit、offset） |
| GET | `/api/sentences/{id}` | 句子详情与重要性特征 |
| POST | `/api/cloze` | 出一组挖空题（sentence_ids、difficulty、mode、n_blanks） |
| POST | `/api/cloze/check` | 判题（key、answers） |
| GET | `/api/quiz/random` | 背题：随机取一个可背诵句子并附带 token 重要度（可选 `exclude` 排除上一句的 id） |
| GET | `/api/quiz/{sentence_id}` | 背题：取指定句子的 `tokens`（重要度、分档、`can_blank`）与相邻句 |
| POST | `/api/quiz/cloze` | 背题：按 `sentence_id` + `spans` 任意挖空生成填空题或选择题；不记进度 |
| POST | `/api/quiz/check` | 背题：判自定义挖空题；不读写进度 |
| GET | `/api/queue` | 取一轮题（limit、order；到期复习优先，再补新句） |
| POST | `/api/review` | 提交评分（sentence_id、quality） |
| GET | `/api/progress` | 当前用户在当前书的复习进度 |
| POST | `/api/progress/reset` | 清空当前用户在当前书的复习进度 |
| POST | `/api/reload` | 重新加载当前书的模型与数据文件 |

除 `/`、`/api/auth/login`、`/api/auth/logout` 和未登录时的 `/api/health` 外，所有 API 都要求有效的登录 Cookie，并且只操作当前用户当前书的进度。路径可用环境变量覆盖：`BOOK_PATH`、`DATA_DIR`、`MODEL_DIR`、`APP_DB_PATH`、`HOST`、`PORT`；测试时 `tests/conftest.py` 会指向临时目录和临时数据库。

背题接口（`/api/quiz/*`）是只读的：不读取也不修改 `progress`、不生成复习卡、不影响队列；`/api/review` 只能用于普通挖空题返回的 key。自定义题和普通题的判题接口共享 `backend/cloze.py` 的规范化与语言模型提示逻辑，但题目 key 的前缀不同（自定义题为 `quiz|...`）。

## 测试与验证

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

当前 75 个测试全部通过（`test_tokenizer.py`、`test_model.py`、`test_prepare.py`、`test_sixiang.py`、`test_importance.py`、`test_cloze.py`、`test_review.py`、`test_api.py`，以及 `test_device.py`、`test_profile.py`、`test_train.py`）。这些测试覆盖设备解析与环境变量选择、通用 profile 校验与合成书籍解析、《思想道德与法治》的版本校验与派生清洗、无章节语料的训练验证集回退、训练书/考题书双输入与单输入、训练数据文件回退、`/api/book` 的书目来源、背题 token 重要度、自定义挖空和背题接口不写进度，以及登录/登出/登录保护、用户与书籍注册表、书籍切换、按用户和书隔离进度、数据库重启持久化、缺失书籍处理。

已完成的验证：

- `backend.prepare` 连续运行两次，`data/sentences.json` 和 `models/tokenizer.json` 的 SHA256 均不变；输出为 `items=4507 trainable=4143 chars=232815`，词表 2238、token 232,239；
- 双书输入（合成训练书含“鑫”标记、考题书含“淼”标记，独立临时目录）实跑 `prepare → train → importance` 全部成功：`sentences.json` 只含考题书、`train_sentences.json` 只含训练书，词表只含训练标记不含考题标记，训练日志显示读取 `train_sentences.json`，重要性只给考题书的 20 个可训练句打分且全部有 `novelty`；默认单书 `prepare` 重跑仍为 `items=4507 trainable=4143 chars=232815`，两份句子文件内容相同且带 `train_book=book_processed.txt` 元数据；
- 解析器 5 个缺陷逐项修复，补齐 5 条节标题长度标注（共 56 条），并把原书第 1003/1004 行之间的换行错位移回（`data/line_fixes.json`，只记录行号和移动字数，不改输入书）。子代理抽查了随机 10 条可训练正文句、全部 7 条 `list/fragment/damaged`、`questions` 块、`学习要点`/`本章小结` 粘连行、5 个节标题标注，以及换行错位修复；未发现新的误判。原书第 322–334 行的编号条目每条独立成行，按设计保留为 `body`（只有被压平成一段的列表才归入 `list`）；
- 修复解析器后用最终语料重训：最佳验证损失 3.7272（困惑度 41.6，第 14 轮），20 轮早停，13.3 分钟；
- 重训后运行 `backend.importance`，`importance.json` 只包含 4143 条可训练句且全部有 `novelty`；子代理复查了修复后的前 10/后 10 与 MMR 学习顺序：前 20 全部可训练（19 条 `body` + 1 条 `summary`），无短残句、问句或重复，前 10 均为强军、国家安全、法治等章节的核心论断；`id3543` 已完整（98 字，以“新的征程上”开头）；MMR 前 15 覆盖 8 个章节、相邻句相似度 0.03–0.12、无完全重复；后 10 为 7–13 字的低信息口号/答句，作为“最不重要”合理；
- 启动真实服务后，`scripts/smoke_test.py` 的 82 项检查全部通过（默认目标为 `http://127.0.0.1:8080`）：覆盖登录保护、登录/me/登出、默认书 `习概` 与书籍列表/切换校验、`/api/book` 的考题书与训练书来源，以及 `/api/health`、`/api/sentences`、`/api/cloze`、`/api/cloze/check`、`/api/queue`、`/api/review` 和背题接口的 token 重要度字段、随机/指定句子、自定义挖空、判题和进度不变断言；`blanks_seen=[2,2,3,3,5,5]`。脚本每次用 `smoke_<时间戳>` 新建一个测试用户，不触碰已有用户进度。
- 无头 Chrome 实际操作登录/退出、复习评分和书籍切换（临时登记同数据的第二本书，结束后清理）：17 项检查全部通过，0 个页面异常、0 个控制台错误。验证了首次登录、普通复习写入数据库、设置页把书切换到另一本后进度为 0、切回“习概”后原进度恢复、第二个用户看不到第一个用户的进度、退出后重新登录进度仍在。由于 Chrome 阻止直接访问 6000 端口，浏览器自动测试启动 Chrome 时加了 `--explicitly-allowed-ports=6000`；另外在安全端口 8000 上验证了不带该参数的普通访问。
- 无头 Chrome 实际点击前端完成 43 项检查并全部通过：四页签、复习的“出题 → 作答 → 判题 → 看答案 → 评分 → 下一题”、设置切换选择题型、浏览页背题入口、背题页签的 token 多档着色、任意选择 token 挖空、答错反馈、看答案、重新选词后再挖、上一句/下一句/随机换句，以及背题前后 `/api/progress` 完全一致；0 个页面异常、0 个控制台错误。测试结束后已清空本轮测试写入的复习进度。

尚未验证/已知限制：

- 当前环境没有 GPU，未在真实 GPU 上训练或推理；CUDA / MPS 的设备解析、`MODEL_DEVICE` 环境变量、无 GPU 时显式指定的报错和设备标签有单元测试覆盖，CPU 训练一次约 12–15 分钟。首次在 GPU 机器上运行请先用 `/api/health` 或训练日志确认实际设备；
- 没有做真实用户长期记忆效果评估，重要性排序与挖空质量仅做了抽样人工检查；
- `body` 中仍有少量非自足句型：14 条以问号结尾且同句无答案的可训练句、184 条短于 15 字的句子、3 组完全重复文本（共 6 条）。它们的学习顺序排名都靠后（前 15 未受影响），本次未改动解析类别，也未在 importance 中去重或过滤问句；
- 分数排序的前列集中在第 13、14 章（前 10 有 7 条第 14 章，前 20 有 18 条第 13/14 章）；MMR 前 15 覆盖 8 章但未设置章节配额，如需更均衡可按章归一化或加配额；
- 界面主要按桌面浏览器设计，未专门适配手机窄屏。
- 登录系统没有密码和权限模型，只适合本机/受信任内网；多用户之间是应用层面的数据隔离，不是抵御恶意访问的安全边界。服务默认为单进程 SQLite 访问，未针对高并发多实例部署做验证。
