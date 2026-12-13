# Aura 开发路线与 TODO 清单

> 当前状态：`v0.1.0 Alpha`（Phase 1 – Phase 4 规划事项已全部完成并合并至 `main`，Ruff / Mypy 0 报错）
> 版本号原则：遵循语义化版本——Bug 修复、性能优化与小幅体验增强走修订号（如 `0.1.1`、`0.1.2`），较大功能里程碑或结构变更再升次版本号（如 `0.2.0`）。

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
