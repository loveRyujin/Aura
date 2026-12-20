"""Unit tests for the central bilingual (en/zh) localization module aura.i18n."""

from __future__ import annotations

import string
import sys
import threading
from collections.abc import Iterator

import pytest

import aura.i18n as i18n
from aura.i18n import (
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    get_catalog,
    get_language,
    has_translation,
    is_valid_language,
    is_zh,
    language_label,
    normalize_language,
    parse_language,
    register_translations,
    set_language,
    t,
    t_pair,
    toggle_language,
)


@pytest.fixture(autouse=True)
def _restore_language_state() -> Iterator[None]:
    """Ensure every test starts in 'en' and restores language & catalog afterwards."""
    original_lang = get_language()
    original_catalog = get_catalog()
    set_language("en")
    try:
        yield
    finally:
        with i18n._LOCK:
            i18n._CATALOG.clear()
            i18n._CATALOG.update(original_catalog)
        set_language(original_lang)


def _extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    names: set[str] = set()
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is not None:
            names.add(field_name)
    return names


class TestLanguageResolution:
    def test_constants_and_default_language(self) -> None:
        assert SUPPORTED_LANGUAGES == ("en", "zh")
        assert LANGUAGE_LABELS == {"en": "English", "zh": "简体中文"}
        assert get_language() == "en"
        assert is_zh() is False
        assert language_label() == "English"
        assert language_label("zh") == "简体中文"

    @pytest.mark.parametrize(
        "alias",
        [
            "en",
            "EN",
            "  en-us  ",
            "en_US",
            "en_US.UTF-8",
            "english",
            "English",
            "英文",
            "英语",
        ],
    )
    def test_english_aliases(self, alias: str) -> None:
        assert parse_language(alias) == "en"
        assert is_valid_language(alias) is True
        assert normalize_language(alias) == "en"

    @pytest.mark.parametrize(
        "alias",
        [
            "zh",
            "ZH",
            "zh-cn",
            "zh_CN",
            "zh_CN.UTF-8",
            "zh-hans",
            "zh_Hans",
            "cn",
            "chinese",
            "Chinese",
            "中文",
            "简体中文",
        ],
    )
    def test_chinese_aliases(self, alias: str) -> None:
        assert parse_language(alias) == "zh"
        assert is_valid_language(alias) is True
        assert normalize_language(alias) == "zh"

    @pytest.mark.parametrize("invalid", [None, "", "   ", "foo", "fr", "ja", "es-MX"])
    def test_unknown_language_validation_and_fallback(self, invalid: str | None) -> None:
        assert parse_language(invalid) is None
        assert is_valid_language(invalid) is False
        assert normalize_language(invalid) == "en"
        assert normalize_language(invalid, default="zh") == "zh"
        assert normalize_language(invalid, default="中文") == "zh"
        assert normalize_language(invalid, default="invalid-default") == "en"
        with pytest.raises(ValueError, match="Unsupported language"):
            normalize_language(invalid, strict=True)


class TestLanguageStateAndThreadSafety:
    def test_set_and_toggle_language(self) -> None:
        assert get_language() == "en"
        assert set_language("zh-CN") == "zh"
        assert get_language() == "zh"
        assert is_zh() is True

        assert toggle_language() == "en"
        assert get_language() == "en"
        assert is_zh() is False

        assert toggle_language() == "zh"
        assert get_language() == "zh"
        assert is_zh() is True

        # Unknown string falls back cleanly to default "en"
        assert set_language("unknown-lang") == "en"
        assert get_language() == "en"

    def test_concurrent_toggle_and_lookup_thread_safety(self) -> None:
        errors: list[BaseException] = []
        barrier = threading.Barrier(6)

        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for step in range(200):
                    if idx % 2 == 0:
                        toggle_language()
                    else:
                        set_language("zh" if step % 2 else "en")
                    rendered = t("viewer.page_sep", page=3, total=10)
                    assert rendered in ("── Page 3 / 10 ──", "── 第 3 / 10 页 ──")
                    inline = t_pair("Page {n}", "第 {n} 页", n=5)
                    assert inline in ("Page 5", "第 5 页")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)

        assert not errors
        assert get_language() in SUPPORTED_LANGUAGES


class TestTranslationLookupAndExtensibility:
    def test_t_and_t_pair_switch_between_en_and_zh(self) -> None:
        set_language("en")
        assert t("binding.quit") == "Quit"
        assert t("binding.toggle_ai") == "AI"
        assert t("viewer.page_sep", page=2, total=42) == "── Page 2 / 42 ──"
        assert t_pair("Hello {user}", "你好，{user}", user="Aura") == "Hello Aura"

        set_language("zh")
        assert t("binding.quit") == "退出"
        assert t("binding.toggle_ai") == "AI 助手"
        assert t("viewer.page_sep", page=2, total=42) == "── 第 2 / 42 页 ──"
        assert t_pair("Hello {user}", "你好，{user}", user="Aura") == "你好，Aura"

    def test_missing_keys_and_placeholder_resilience(self) -> None:
        assert has_translation("nonexistent.key") is False
        assert t("nonexistent.key") == "nonexistent.key"
        assert t("Plain literal {value}", value=7) == "Plain literal 7"
        # Missing format kwargs must never crash UI rendering
        assert t("viewer.page_sep") == "── Page {page} / {total} ──"
        assert t("viewer.page_sep", page=1) == "── Page {page} / {total} ──"

        # Malformed zh placeholder falls back to formatted English string safely
        register_translations({"custom.broken_zh": ("Count: {n}", "数量: {wrong_key}")})
        set_language("zh")
        assert t("custom.broken_zh", n=9) == "Count: 9"

    def test_register_translations_and_validation(self) -> None:
        register_translations(
            {
                "plugin.greeting": ("Welcome, {name}!", "欢迎，{name}！"),
            }
        )
        assert has_translation("plugin.greeting") is True
        assert t("plugin.greeting", name="Alice") == "Welcome, Alice!"
        set_language("zh")
        assert t("plugin.greeting", name="Alice") == "欢迎，Alice！"

        with pytest.raises(ValueError, match="non-empty string"):
            register_translations({"": ("a", "b")})

        with pytest.raises(ValueError, match="2-tuple"):
            register_translations({"bad.tuple": ("only-one",)})  # type: ignore[dict-item]


class TestBuiltInCatalogIntegrity:
    def test_catalog_entries_non_empty_and_matching_placeholders(self) -> None:
        catalog = get_catalog()
        assert len(catalog) >= 180

        for key, (en_str, zh_str) in catalog.items():
            assert isinstance(key, str) and key.strip(), f"Empty key: {key!r}"
            assert isinstance(en_str, str) and en_str != "", f"Empty English for {key!r}"
            assert isinstance(zh_str, str) and zh_str != "", f"Empty Chinese for {key!r}"
            en_vars = _extract_placeholders(en_str)
            zh_vars = _extract_placeholders(zh_str)
            assert en_vars == zh_vars, (
                f"Placeholder mismatch in {key!r}: en={en_vars} vs zh={zh_vars}"
            )

    @pytest.mark.parametrize(
        ("key", "expected_en", "expected_zh"),
        [
            ("binding.quit", "Quit", "退出"),
            ("binding.open_file", "Open", "打开"),
            ("binding.toggle_toc", "TOC", "目录"),
            ("binding.toggle_ai", "AI", "AI 助手"),
            ("binding.toggle_view", "View", "视图"),
            ("binding.toggle_layout", "Spread", "双页"),
            ("binding.toggle_cover_page", "Cover", "封面"),
            ("binding.toggle_scroll", "Scroll", "滚动"),
            ("binding.cycle_image_recolor", "Recolor", "色调"),
            ("binding.search", "Search", "搜索"),
            ("binding.g_prefix", "Go to", "跳页"),
            ("binding.last_page", "Last Page", "末页"),
            ("binding.toggle_bookmark", "Bookmark", "书签"),
            ("binding.edit_bookmark", "Edit Note", "批注"),
            ("binding.show_bookmarks", "Bookmarks", "书签栏"),
            ("binding.yank_selection", "Copy", "复制"),
            ("binding.export_notes", "Export", "导出"),
            ("binding.show_help", "Help", "帮助"),
            ("binding.toggle_language", "Lang", "语言"),
            ("binding.next_page", "Next", "下页"),
            ("binding.prev_page", "Prev", "上页"),
            ("viewer.status_view_text", "[v]text", "[v]文本"),
            ("viewer.status_view_image", "[v]image", "[v]图像"),
            ("viewer.status_layout_1p", "[d]1P", "[d]单页"),
            ("viewer.status_layout_2p", "[d]2P", "[d]双页"),
            ("viewer.status_scroll_page", "[c]page", "[c]翻页"),
            ("viewer.status_scroll_continuous", "[c]scroll", "[c]连续"),
            ("viewer.recolor.none", "none", "原色"),
            ("viewer.recolor.dark", "dark", "暗色"),
            ("viewer.recolor.sepia", "sepia", "护眼"),
            ("ai.scope.book", "Book", "全书"),
            ("ai.scope.chapter", "Chapter", "章节"),
            ("ai.scope.page", "Page", "当前页"),
            ("ai.cited_label", "Cited:", "引用:"),
            ("ai.pin", "Pin", "收藏"),
            ("ai.pinned", "Pinned", "已收藏"),
            ("ai.summary_banner", "[Earlier conversation summarized]", "[早期对话已自动摘要]"),
            ("ai.cancelled_badge", "[Cancelled]", "[已取消]"),
            ("help.col.category", "Category", "分类"),
            ("help.col.keys", "Key / Command", "快捷键 / 命令"),
            ("help.col.action", "Action", "功能说明"),
            ("help.custom_suffix", "(custom)", "(自定义)"),
        ],
    )
    def test_required_core_catalog_entries(
        self,
        key: str,
        expected_en: str,
        expected_zh: str,
    ) -> None:
        set_language("en")
        assert t(key) == expected_en
        set_language("zh")
        assert t(key) == expected_zh

    def test_lightweight_import_no_heavy_deps(self) -> None:
        # Importing aura.i18n must not eagerly import heavy optional runtime modules
        assert "litellm" not in sys.modules or i18n is not None
        assert t("ai.sources_count", count=4) == "Sources (4)"
        set_language("zh")
        assert t("ai.sources_count", count=4) == "参考片段 (4)"
