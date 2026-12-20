"""Textual Ctrl+P Command Palette provider for Aura reader actions, chapters, bookmarks & AI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from textual.command import DiscoveryHit, Hit, Hits, Provider

from aura.i18n import get_catalog, t, t_pair

if TYPE_CHECKING:
    from aura.app import AuraApp


@dataclass(frozen=True)
class _PaletteEntry:
    title: str
    help_text: str
    callback: Callable[[], Any]
    search_aliases: str = ""


_QUICK_SLASH_SPECS: tuple[tuple[str, str], ...] = (
    ("/summary", "palette.slash.summary.desc"),
    ("/keypoints", "palette.slash.keypoints.desc"),
    ("/translate", "palette.slash.translate.desc"),
    ("/quiz", "palette.slash.quiz.desc"),
    ("/vision", "palette.slash.vision.desc"),
)


def _bilingual_entry(
    title_key: str,
    help_key: str,
    callback: Callable[[], Any],
    catalog: dict[str, tuple[str, str]],
) -> _PaletteEntry:
    en_title, zh_title = catalog.get(title_key, ("", ""))
    en_help, zh_help = catalog.get(help_key, ("", ""))
    aliases = " ".join(filter(None, (en_title, zh_title, en_help, zh_help)))
    return _PaletteEntry(
        t(title_key),
        t(help_key),
        callback,
        search_aliases=aliases,
    )


class AuraCommandProvider(Provider):
    """Command palette provider exposing reader actions, TOC jumps, bookmarks, and AI commands."""

    def _aura_app(self) -> AuraApp | None:
        app = self.app
        if hasattr(app, "action_open_file") and hasattr(app, "_bookmarks"):
            return app  # type: ignore[return-value]
        return None

    def _collect_entries(self) -> list[_PaletteEntry]:
        app = self._aura_app()
        if app is None:
            return []

        catalog = get_catalog()
        entries: list[_PaletteEntry] = [
            _bilingual_entry(
                "palette.open_file.title",
                "palette.open_file.help",
                app.action_open_file,
                catalog,
            ),
            _PaletteEntry(
                t_pair(
                    "Switch Language (English / 简体中文)",
                    "切换语言（简体中文 / English）",
                ),
                t_pair(
                    "Toggle UI language between English and Simplified Chinese (F2 / /lang)",
                    "在简体中文与英文界面语言之间切换 (F2 / /lang)",
                ),
                app.action_toggle_language,
                search_aliases=(
                    "Switch Language (English / 简体中文) 切换语言（简体中文 / English） "
                    "Switch UI language 切换界面语言 F2 /lang"
                ),
            ),
            _bilingual_entry(
                "palette.toggle_toc.title",
                "palette.toggle_toc.help",
                app.action_toggle_toc,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_ai.title",
                "palette.toggle_ai.help",
                app.action_toggle_ai,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_view.title",
                "palette.toggle_view.help",
                app.action_toggle_view,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_layout.title",
                "palette.toggle_layout.help",
                app.action_toggle_layout,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_cover_page.title",
                "palette.toggle_cover_page.help",
                app.action_toggle_cover_page,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_scroll.title",
                "palette.toggle_scroll.help",
                app.action_toggle_scroll,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_fit_mode.title",
                "palette.toggle_fit_mode.help",
                app.action_toggle_fit_mode,
                catalog,
            ),
            _bilingual_entry(
                "palette.cycle_image_recolor.title",
                "palette.cycle_image_recolor.help",
                app.action_cycle_image_recolor,
                catalog,
            ),
            _bilingual_entry(
                "palette.search.title",
                "palette.search.help",
                app.action_search,
                catalog,
            ),
            _bilingual_entry(
                "palette.go_to_page.title",
                "palette.go_to_page.help",
                app.action_go_to_page,
                catalog,
            ),
            _bilingual_entry(
                "palette.yank_selection.title",
                "palette.yank_selection.help",
                app.action_yank_selection,
                catalog,
            ),
            _bilingual_entry(
                "palette.toggle_bookmark.title",
                "palette.toggle_bookmark.help",
                app.action_toggle_bookmark,
                catalog,
            ),
            _bilingual_entry(
                "palette.edit_bookmark.title",
                "palette.edit_bookmark.help",
                app.action_edit_bookmark,
                catalog,
            ),
            _bilingual_entry(
                "palette.show_bookmarks.title",
                "palette.show_bookmarks.help",
                app.action_show_bookmarks,
                catalog,
            ),
            _bilingual_entry(
                "palette.export_notes.title",
                "palette.export_notes.help",
                app.action_export_notes,
                catalog,
            ),
            _bilingual_entry(
                "palette.switch_ai_model.title",
                "palette.switch_ai_model.help",
                app.action_switch_ai_model,
                catalog,
            ),
            _bilingual_entry(
                "palette.show_help.title",
                "palette.show_help.help",
                app.action_show_help,
                catalog,
            ),
        ]

        for slash_cmd, desc_key in _QUICK_SLASH_SPECS:
            desc = t(desc_key)
            en_desc, zh_desc = catalog.get(desc_key, (desc, desc))
            entries.append(
                _PaletteEntry(
                    t("palette.slash.entry_title", cmd=slash_cmd, desc=desc),
                    t("palette.slash.entry_help", cmd=slash_cmd),
                    partial(app.run_quick_slash_command, slash_cmd),
                    search_aliases=f"AI {slash_cmd} {en_desc} {zh_desc}",
                )
            )

        entries.extend(self._collect_bookmark_entries(app))
        entries.extend(self._collect_chapter_entries(app))
        return entries

    def _collect_chapter_entries(self, app: AuraApp) -> list[_PaletteEntry]:
        entries: list[_PaletteEntry] = []
        toc_entries = app.get_palette_toc_entries()
        for entry in toc_entries:
            if entry.page < 0:
                continue
            title = entry.title.strip()
            if not title:
                continue
            page_num = entry.page + 1
            label = t("palette.chapter.title", title=title, page=page_num)
            entries.append(
                _PaletteEntry(
                    label,
                    t("palette.chapter.help", page=page_num),
                    partial(app.jump_to_document_page, entry.page),
                    search_aliases=f"Chapter 章节 {title} p.{page_num}",
                )
            )
        return entries

    def _collect_bookmark_entries(self, app: AuraApp) -> list[_PaletteEntry]:
        entries: list[_PaletteEntry] = []
        for bm in app.get_palette_bookmarks():
            page_num = bm.page + 1
            bm_title = (bm.title or "").strip() or t("palette.bookmark.untitled")
            label = t("palette.bookmark.title", page=page_num, title=bm_title)
            detail = (
                bm.note
                or bm.excerpt
                or t("palette.bookmark.help_default", page=page_num)
            ).strip()
            detail_one_line = " ".join(detail.split())[:80]
            entries.append(
                _PaletteEntry(
                    label,
                    detail_one_line,
                    partial(app.jump_to_document_page, bm.page),
                    search_aliases=f"Bookmark 书签 p.{page_num} {bm_title}",
                )
            )
        return entries

    async def discover(self) -> Hits:
        for item in self._collect_entries():
            yield DiscoveryHit(
                display=item.title,
                command=item.callback,
                text=item.title,
                help=item.help_text,
            )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for item in self._collect_entries():
            score = matcher.match(item.title)
            if score <= 0 and item.help_text:
                help_score = matcher.match(f"{item.title} {item.help_text}")
                if help_score > 0:
                    score = help_score * 0.75
            if score <= 0 and item.search_aliases:
                alias_score = matcher.match(item.search_aliases)
                if alias_score > 0:
                    score = alias_score * 0.7
            if score > 0:
                yield Hit(
                    score=score,
                    match_display=matcher.highlight(item.title),
                    command=item.callback,
                    text=item.title,
                    help=item.help_text,
                )
