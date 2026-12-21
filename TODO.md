# Aura 开发路线与 TODO 清单

> 当前状态：`v0.2.2`（Phase 1 – Phase 4、双页阅读布局、全栈性能优化审计、图像模式单页连续滚动、`v0.2.1` P0 修复及 `v0.2.2` P1 体验打磨与中英双语国际化已全部发布，509 项测试全部通过，Ruff / Mypy 0 报错）
> 版本号原则：遵循语义化版本——Bug 修复、性能优化与小幅体验增强走修订号（如 `0.2.1`、`0.2.2`），较大功能里程碑或结构变更再升次版本号（如 `0.3.0`）。

---

## 已完成（Phase 1：地基加固、性能修复与工具链升级）

- [x] **路径归一化与原子写盘**：`PDFEngine`、`RAGService`、`BookmarkManager`、`RecentFileManager`、`SessionManager` 统一归一化路径；JSON 持久化改为临时文件 + `os.replace` 原子写入，书签增加 mtime 内存缓存
- [x] **RAG 稳定性与异步化**：后台线程切块并隔离独立 PyMuPDF 句柄，校验模型名/维度/切片参数变更并重建 `vec_chunks`，支持 `cancel_event` 中断，索引失败自动降级为当前页对话模式
- [x] **渲染引擎与阅读器性能**：拆分 `_doc_lock` / `_cache_lock`、无锁元数据读取、文本/图像有界 LRU 缓存、图像异步预取与 Resize 防抖重绘、连续滚动视口 DOM 回收
- [x] **大 PDF 异步打开**：`_open_pdf` 异步化并即时反馈加载状态，直接恢复历史页码，隐藏状态延迟加载 TOC 且超大目录有界展开
- [x] **AI 上下文与安全**：System Prompt 及 `/summary`、`/keypoints`、`/translate`、`/quiz` 注入当前页/章节上下文；对话历史压缩加锁防竞态；全面转义 Rich/Textual Markup；流式渲染按 40ms 节流
- [x] **工程与依赖升级**：拆分弹窗至 `aura/widgets/modals.py`；同步 PyInstaller 打包脚本与 CI 烟雾测试；升级至 PyMuPDF 2.2 / Textual 8.2 / LiteLLM 1.113 / Pillow 13；引入 Ruff 并消除 Python 3.14 SWIG 退出警告

---

## Phase 2：阅读器核心体验打磨（近期优先）

- [x] **跳转历史栈（`Ctrl+o` / `Ctrl+i`）**：记录目录、书签、搜索、`g` 跳页前的阅读位置，支持一键后退与前进（`aura/widgets/pdf_viewer.py`、`aura/app.py`）
- [x] **搜索体验升级**：支持页内关键词高亮、主视图 `n` / `N` 跳转下一处/上一处匹配，以及大小写敏感与正则开关（`aura/pdf_engine.py`、`aura/widgets/search_dialog.py`）
- [x] **图像模式缩放**：补充 `+` / `-` / `0` 手动缩放及适应宽度/高度模式（`aura/widgets/pdf_viewer.py`）
- [x] **完整 Vim 导航键位**：增加 `j` / `k` 滚屏、`Ctrl+d` / `Ctrl+u` 半页滚动、`gg` / `G` 跳转首尾页（`aura/app.py`、`aura/widgets/pdf_viewer.py`）
- [x] **多格式电子书支持**：放开 `FileDialog` 过滤并适配 PyMuPDF 原生支持的 **EPUB / MOBI / XPS / CBZ** 格式（`aura/widgets/file_dialog.py`、`aura/pdf_engine.py`）

---

## Phase 3：AI 阅读能力质变（核心差异化）

- [x] **RAG 引用溯源一键跳转（Citation Jump）**：引导模型在回答中附带 `[p.42]` 页码标记，在 `AISidebar` 中支持点击链接/页码胶囊或 `Ctrl+G` 快捷键直达 `PDFViewer` 对应页并折叠预览命中片段（`aura/ai_service.py`、`aura/widgets/ai_sidebar.py`）
- [x] **混合检索（FTS5 + `sqlite-vec`）**：引入 SQLite 原生 FTS5 全文检索并与向量检索结果做 RRF 融合排序，支持离线 FTS5 降级并自动补建历史索引，提升代码标识符、公式和专有名词召回率（`aura/vector_store.py`、`aura/rag.py`）
- [x] **多模态视觉问答（`/vision`）**：复用 `PDFEngine.render_page_image()` 将当前页渲染图发送给支持 Vision 的模型，解决复杂公式、架构图、表格与扫描版 PDF 阅读痛点（`aura/ai_service.py`、`aura/app.py`）
- [x] **上下文作用域切换与配置体验优化**：
  - 侧栏支持 `Ctrl+S` / 工具栏点击显式切换作用域（全书 RAG / 当前章节 / 当前页）
  - 自动读取 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` 环境变量兜底，提供无配置首次启动向导
  - 支持 `Ctrl+T` / `/model` 运行时切换模型、原子保存配置与显示 Token 消耗统计
- [x] **对话输入增强**：侧栏 `ChatInput` 支持 `↑` / `↓` 历史提问翻阅（保留未发送草稿）与 `Shift+Enter` / `Ctrl+J` 多行输入（`aura/widgets/ai_sidebar.py`）

---

## Phase 4：知识沉淀与工程分发（中长期）

- [x] **书签升级为批注笔记 + Markdown 导出**：`Bookmark` 扩展 `note`/`excerpt`、`EditBookmarkScreen` 支持标题/笔记/摘录、`AISidebar` 支持星标精选问答（`☆ Pin` / `Ctrl+B`），按 `E` 或书签栏 `x` 导出兼容 Obsidian / Logseq 的 YAML Frontmatter Markdown（`aura/exporter.py`、`aura/widgets/modals.py`）
- [x] **统一存储与 XDG 目录规范**：引入 `aura/paths.py`（`platformdirs` / `XDG_*` 拆分 config/data/cache，支持 `--paths` 与 `--clear-cache`）及 `aura/storage.py`（统一 SQLite 存储书签、会话、消息和最近阅读记录，并在首次启动自动幂等迁移旧 `~/.config/aura/*.json` 数据）
- [x] **静态类型检查与质量门禁**：在开发依赖及 GitHub CI / Release 流程中引入 `mypy`（`uv run mypy aura`）强制检查
- [x] **个性化与正式分发**：支持 `[ui]` / `[ui.colors]` 自定义主题、`/theme` 运行时切换及 `[ui.keybindings]` 键位映射；新增 PyPI Trusted Publishing（`ENABLE_PYPI_PUBLISH` 开关）与 Homebrew Formula 模板/自动渲染（`packaging/homebrew/aura.rb`）

---

## 近期已完成（Post-Phase 4 增量）

- [x] **图像模式单页连续滚动（`c`）、逐页水平居中与多协议裁剪优化**（`179290d`）：支持单页图像模式页内垂直滚动（`j`/`k`/`Ctrl+d`/`Ctrl+u`/`PageUp`/`PageDown`/`Home`/`End` 与滚轮）及单页连续滚动模式（`c`），逐页严格水平居中并将最大缩放上限稳定约束在视口宽度 `FIT-W`（`100%`）；按页纵横比预占位实现零布局偏移（Zero-CLS）并在缩放、窗口 Resize 及翻页边界保持滚动锚点；底层实现 Sixel 缓存缩放裁剪（消除重复全页 `resize` 与悬停探测误编码）及 Kitty TGP `U=1` 虚拟占位网格与视口回收期 `d=I` 显存释放（`aura/widgets/pdf_viewer.py`、`aura/widgets/tgp_image.py`、`aura/app.py`）

---

## 已完成（v0.2.1：P0 优先修复——核心稳定性、检索召回与首次上手）

- [x] **延迟 `textual_image` 终端探测与 `pymupdf4llm` 按需导入**：将终端图形协议探测推迟至首次进入 `ViewMode.IMAGE` 并校验 `stdin.isatty() and stdout.isatty()`，修复非交互 `stdin` 重定向导致的 `termios.error` 崩溃与文本模式冷启动 ~2.0s 超时卡顿，同时按需懒加载 `pymupdf4llm`（`aura/widgets/pdf_viewer.py`、`aura/widgets/tgp_image.py`、`aura/pdf_engine.py`）
- [x] **修复真实 PDF 切块退化**：将 `PDFEngine` 切块文本提取从 `get_text("text")` 升级为 `page.get_text("blocks", flags=TEXT_DEHYPHENATE)`，按结构化文本块与句边界切分并保留跨页 overlap，解决段落合并失效退化为纯字符滑窗硬切与断词截断问题（`aura/chunker.py`）
- [x] **修复中文 FTS5 全文检索 0 命中与停用词稀释**：写入与查询两侧对连续 CJK 字符生成重叠二元词（bigram + 单字兜底），保留含连字符/点号的代码与模型复合标识符（如 `gpt-4o-mini`、`sqlite_vec.load`），并过滤英文高频停用词（`aura/vector_store.py`）
- [x] **打通首次配置向导与配置文件写回一致性**：修复 `ModelConfigScreen` 切换 Provider 时残留默认模型名（如 `ollama/gpt-4o-mini`）且未同步切换 `[embedding]` 的问题；统一 `config.example.toml` 默认配置；修复 `AppConfig.save()` 忽略当前 `./aura.toml` 写回路径、`/theme` 切换未持久化及 TOML 语法错误未友好捕获的问题（`aura/widgets/modals.py`、`aura/config.py`、`config.example.toml`、`aura/app.py`）
- [x] **修复多轮对话历史断层、压缩后引用丢失与取消状态不同步**：对齐 `_build_messages` 保留轮数（3 轮）与 `maybe_compress()` 触发阈值（5 轮及切换会话重置计数器）避免早期轮次静默丢弃；防止后台压缩完成触发 `rebuild_chat()` 清空刚生成的 `Sources (N) ▸` 溯源卡片；同步 `Esc` 取消流式回答时的界面气泡与底层消息状态（`aura/ai_service.py`、`aura/widgets/ai_sidebar.py`）
- [x] **补齐根目录 `LICENSE` 文件与 `pyproject.toml` 许可证元数据**：新增 MIT `LICENSE` 并在 `pyproject.toml` 补充 `license` 字段，满足 `brew audit` 与正式开源分发合规要求（`LICENSE`、`pyproject.toml`、`packaging/homebrew/aura.rb`）

---

## 已完成（v0.2.2：P1 体验打磨与中英双语国际化）

- [x] **建索引期间解除非全书模式输入锁定与 Embedding 重试兼容**：索引构建期间放开 `Page` / `Chapter` 作用域及 `/summary`、`/vision`、`/translate` 输入；为 Embedding 429 限流补充指数退避等待，并对不支持 `dimensions` 参数的第三方 OpenAI 兼容接口自动降级（`aura/widgets/ai_sidebar.py`、`aura/rag.py`、`aura/embedding.py`）
- [x] **目录树跳级修复、加密 PDF 句柄防泄漏与缩窄钳制**：`TOCPanel` 将 `node_stack` 改为记录 `(level, node)` 修复 `1 -> 3` 跳级节点丢失并过滤 `page <= 0` 无效页码；加密 PDF 抛错时关闭 `_doc` 并给出友好提示；终端缩窄时同步钳制 `TOCPanel` 宽度（`aura/widgets/toc_panel.py`、`aura/pdf_engine.py`）
- [x] **文件选择器上级导航与隐藏目录过滤**：`FileDialog` 新增 `..` / `Backspace` 返回上级目录、`~` 回主目录及路径输入栏，默认隐藏 `.git` / `.cache` 等点文件与点目录（`aura/widgets/file_dialog.py`）
- [x] **页内搜索跨行断词定位、单页多命中遍历与列表高亮保护**：统一搜索与摘要提取的 `TEXT_DEHYPHENATE` 标志，放开每页仅返回 1 处匹配的限制并复用文档句柄，保护 Markdown 无序列表符号 `-` / `*` 不被高亮标记破坏，支持命中结果自动滚入视口（`aura/pdf_engine.py`、`aura/widgets/pdf_viewer.py`）
- [x] **图像模式比例修正、`FIT_HEIGHT` 循环、格式切换复位与扫描页引导**：移除 `_compressed_image_target_aspect` 对页面的非等比挤压变形；让 `f` 键循环覆盖 `FIT_PAGE -> FIT_WIDTH -> FIT_HEIGHT`；修复打开 `.cbz` 后再开普通 PDF/EPUB 仍卡在 `IMAGE` 模式的问题；扫描页在文本模式空白时提示按 `v` 切图像模式或用 `/vision`（`aura/widgets/pdf_viewer.py`）
- [x] **AI 侧边栏命令参数透传、`Tab` 补全、键盘切换会话与引用区间解析**：为 `/summary`、`/keypoints`、`/quiz` 透传 `{args}` 附加指令；补齐 `#slash-hint` 的 `Tab` 自动补全；让历史会话列表支持键盘焦点切换并突破 10 条硬上限；支持 `[p.12-14]` / `[pp. 12, 15]` 页码区间引用点击及越界校验（`aura/ai_service.py`、`aura/widgets/ai_sidebar.py`）
- [x] **TUI 文本选中复制（`y`）、多行摘录编辑与文档链接跳转**：接入 Textual `screen.get_selected_text()` 支持 `y` 复制与 `M` 自动带入选中文本；修复书签标题框按 `Enter` 误提交弹窗的问题，将 `#bookmark-excerpt-input` 升级为多行 `TextArea` 并支持从当前页段落列表键盘勾选摘录；接通文档内 Markdown 链接点击跳转（`aura/widgets/modals.py`、`aura/widgets/pdf_viewer.py`）
- [x] **快捷键帮助面板（`?`）、`Ctrl+P` 命令面板、CLI 增强与文档同步**：新增 `?` 快捷键速查弹窗并向 `Ctrl+P` 注册阅读动作/目录/斜杠命令 Provider；CLI 新增 `--page/-p`、`--resume/-r` 与 `--doctor`（整合 `scripts/check_terminal.py`）；在 `README.md` 同步已上线的 `d`/`D` 双页模式、图像连续滚动 `c` 等键位说明（`aura/app.py`、`aura/__main__.py`、`README.md`）
- [x] **深色模式图像护眼反色（`i`）与状态栏/目录/搜索实时反馈**：支持 `i` 键切换图像暗色反色/护眼色调；状态栏展示阅读百分比与当前章节名；目录栏显示页码并高亮跟随当前页，搜索弹窗补充实时结果反馈（`aura/pdf_engine.py`、`aura/widgets/toc_panel.py`、`aura/widgets/search_dialog.py`）
- [x] **中英双语界面（English / 简体中文）与热切换、终端探测修复**：新增 `aura/i18n.py` 双语核心，覆盖主界面、阅读器、目录、弹窗、帮助、命令面板、AI 侧栏/服务与 `--doctor`，支持 `F2` / `/lang [zh|en]` / `Ctrl+P` 实时切换、`--lang` CLI 参数与 `[ui] language` 持久化；在 Textual 启动前执行 TTY 图形协议探测以防止误降级为 Halfcell 马赛克渲染（`aura/i18n.py`、`aura/app.py`、`aura/widgets/tgp_image.py`）

---

## `v0.3.0`（Phase 5：核心产品力跃迁）

### 阅读与多格式引擎

- [ ] **自动裁切白边（`crop-margins`）**：基于页面内容包围盒无损裁除学术论文与扫描件大白边，提升终端内字号可读性并彻底替代有损比例挤压（`aura/pdf_engine.py`、`aura/widgets/pdf_viewer.py`）
- [ ] **EPUB / MOBI 真正流式重排模式（Reflowable eBook Mode）**：识别 `doc.is_reflowable`，随终端字号与视口变化动态 `doc.layout(...)`，改用稳定章节/字节锚点记录阅读进度与书签，并在文本模式下提供 `[图 N — 按 Enter 预览原图]` 弹窗查看插图（`aura/pdf_engine.py`、`aura/widgets/pdf_viewer.py`）
- [ ] **智能双页跨页与公式/表格局部高清放大镜**：在 `spread_pages_for()` 中对横向宽幅图表页（`ar > 1.1`）自动单页独占、支持漫画/古籍 RTL 右起翻页，并允许在文本阅读时一键弹出当前页公式或复杂表格区域的局部高清渲染图（`aura/widgets/pdf_viewer.py`、`aura/pdf_engine.py`）

### AI 阅读助手与混合检索

- [ ] **有界 Agentic 阅读循环（LLM Tool-Use）与多页 `/vision`**：为 `AIService` 提供只读工具集（`get_toc`、`read_pages`、`search_book`、`inspect_page_vision`）并在侧边栏实时展示调用步骤，支持自主跨页追踪引用与对比分析；扩展 `/vision 12-14` 多页图文联合问答（`aura/ai_service.py`、`aura/widgets/ai_sidebar.py`）
- [ ] **元数据过滤章节级 RAG、相邻切片拼接与内容指纹缓存**：在 `VectorStore.search_hybrid` 中增加页码区间 `WHERE` 过滤解决长章节硬截断，自动合并相邻命中切片，按文件内容哈希命名索引缓存（移动/重命名书籍不丢索引），并识别 PDF 逻辑页码标签（如前言罗马数字 `iv` 与正文 `1`）（`aura/vector_store.py`、`aura/rag.py`、`aura/pdf_engine.py`）
- [ ] **跨书知识库问答（Collections）与可选 Rerank 重排**：支持按标签/分组对多本书籍联合检索并输出 `[书名 · p.N]` 引用，可选接入 `litellm.arerank` 执行二阶段精排（`aura/rag.py`、`aura/vector_store.py`、`aura/ai_service.py`）

### 知识沉淀与书架入口

- [ ] **无参数启动交互式书架主页（Bookshelf Dashboard）**：引入持久化 `books` 表解耦最近记录 20 条上限，无参数启动展示阅读进度条、格式标签、笔记数/RAG 索引状态徽章、模糊搜索与 `1–9` / `Enter` 秒开续读（`aura/storage.py`、`aura/app.py`）
- [ ] **单页多条批注、原生 PDF 高亮同步与全局知识搜索**：将 `bookmarks` 表主键升级为自增 `id` 支持同页多处摘录批注，通过 `page.annots()` 读取 PDF 内嵌高亮/批注，并提供跨全书笔记、摘录与星标问答的 FTS5 全局检索弹窗（`aura/storage.py`、`aura/pdf_engine.py`、`aura/widgets/modals.py`）
- [ ] **可配置自定义斜杠命令 `[[ai.commands]]` 与增强版 Obsidian 导出**：允许在 `aura.toml` 自定义提示词命令模板（如 `/flashcards`、`/critique`），导出 Markdown 时支持指定 Obsidian Vault 目录、`file://...#page=N` / `aura --page N` 深链与文档元数据 Frontmatter（`aura/config.py`、`aura/ai_service.py`、`aura/exporter.py`）

---

## `v0.4.0+`（Phase 6：架构演进、测试与分发瘦身）

- [ ] **移除外部 `poppler-utils`（`pdf2image`）二进制依赖**：统一采用内置 PyMuPDF（`>=2.2`）内存渲染路径，省去每页 `pdftocairo` 子进程启动与临时 PNG 磁盘读写开销，移除 Homebrew `depends_on "poppler"` 降低跨平台安装门槛（`aura/pdf_engine.py`、`pyproject.toml`、`packaging/homebrew/aura.rb`）
- [ ] **SQLite `schema_version` 迁移机制与 WAL / 后台异步持久化**：为 `aura.db` 建立版本化 Schema 迁移器支撑 Phase 5 表演进，为 `VectorStore` 开启 `WAL`、`busy_timeout` 与清缓存后失效句柄自动重连，并将 `SessionManager` 改为非阻塞增量异步落盘（`aura/storage.py`、`aura/vector_store.py`）
- [ ] **拆解 `AuraApp` 并启用轮转 TUI 日志文件**：将 `AIController`、`IndexingController`、`SearchController` 从 `aura/app.py` 剥离降低异步 Worker 竞态风险；在 `$XDG_CACHE_HOME/aura/logs/aura.log` 写入轮转日志并支持 `--debug`（`aura/app.py`、`aura/paths.py`）
- [ ] **PyInstaller 独立包瘦身、`--doctor` 二进制烟雾测试、Windows CI 与 Homebrew 自动发布**：排除未使用的 `litellm.proxy` / `litellm.rust_bridge` / `litellm.integrations` 并改用 `--collect-submodules=aura`；CI 烟雾测试升级为 `--doctor` 真实渲染 + `sqlite_vec` 自检；补齐 Windows CI 矩阵与 `homebrew-tap` 自动推送（`packaging/`、`.github/workflows/`）
- [ ] **补齐 `ai_sidebar` / `modals` 测试盲区并规范演示脚本命名**：新增独立的 `tests/test_ai_sidebar.py` 与 `tests/test_modals.py` 覆盖侧栏与弹窗表单提交；将 `scripts/test_*.py` 重命名为 `scripts/demo_*.py`，避免 pytest 自动发现误执行挂起（`tests/`、`scripts/`）
