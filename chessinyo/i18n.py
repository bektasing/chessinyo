"""Instant EN / TR internationalization catalog for Chessinyo (default: English)."""

from __future__ import annotations

import sys
from typing import Dict, Optional, Tuple

DEFAULT_LANGUAGE: str = "en"
SUPPORTED_LANGUAGES: Tuple[str, ...] = ("en", "tr")


def normalize_language(language: Optional[str]) -> str:
    """Return a valid language code ('en' or 'tr'), defaulting to English."""
    if isinstance(language, str):
        code = language.strip().lower()
        if code in SUPPORTED_LANGUAGES:
            return code
    return DEFAULT_LANGUAGE


def shortcut_prefix() -> str:
    """Return platform-idiomatic shortcut modifier prefix."""
    return "⌘⇧" if sys.platform == "darwin" else "Ctrl+Shift+"


TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        # Mini Bar controls
        "live": "Live",
        "arrows": "Arrows",
        "settings_tip": "Settings",
        "close_tip": "Quit Chessinyo",
        "live_tip": "Toggle Live Watching ({mod}P)",
        "arrows_tip": "Show / Hide Arrows ({mod}H)",

        # Status text (compact for Mini Bar)
        "status_no_board": "No board",
        "status_waiting_board": "Waiting for board",
        "status_your_turn": "Your turn · {side}",
        "status_opponent_turn": "Opponent · {side}",
        "status_turn_only": "Turn: {side}",
        "status_game_over": "Game over ({result})",
        "status_detecting": "Detecting...",
        "status_board_not_found": "Board not found",
        "status_no_screen_perm": "Screen permission needed",
        "status_no_undo": "Nothing to undo",
        "status_engine_error": "Engine error: {error}",

        # Sides
        "side_white": "White",
        "side_black": "Black",

        # Settings drawer: Play Style
        "style_normal": "Normal",
        "style_aggressive": "Aggressive",
        "style_normal_tip": "Normal Mode: Top 3 balanced moves (solo purple arrow for forced mate)",
        "style_aggressive_tip": "Aggressive Mode: Brilliant sacrifices (Turquoise) & Gambits (Orange)",

        # Settings drawer: Analysis Speed
        "speed_fast": "Fast",
        "speed_balanced": "Balanced",
        "speed_deep": "Deep",
        "speed_fast_tip": "Fast (3 min Blitz) — 0.15s",
        "speed_balanced_tip": "Balanced (5 min Blitz) — 0.25s",
        "speed_deep_tip": "Deep Analysis — 0.50s",

        # Settings drawer: Human Mode
        "human_mode": "Human Mode",
        "human_mode_desc": "Natural move selection & human-like arrow delay",
        "human_mode_on": "ON",
        "human_mode_off": "OFF",

        # Settings drawer: Language
        "lang_en_tip": "Switch interface language to English",
        "lang_tr_tip": "Arayüz dilini Türkçe yap",

        # Drawer tabs & Gambits panel
        "tab_settings": "Settings",
        "tab_gambits": "Gambits",
        "gambit_group_white": "WHITE",
        "gambit_group_black": "BLACK",
        "gambit_clear": "Clear",
        "gambit_clear_tip": "Unlock active gambit",
        "gambit_status_none": "Select a gambit to lock trap lines",
        "gambit_status_in_book": "{name} • In Book",
        "gambit_status_in_book_note": "{name} • In Book · {note}",
        "gambit_status_out_of_book": "{name} • Out of Book (Aggressive Engine)",
        "gambit_note_win_short": "Win {pct}%",
        "gambit_note_win_full": "Win {pct}% ({games} games)",
        "gambit_note_main_line": "Main line",
        "gambit_note_sideline": "Gambit sideline",
        "gambit_empty_book": "Gambit book unavailable",
        "gambit_tip_available": "{desc} ({eco})",
        "gambit_tip_unavailable": "{desc} ({eco}) — Unavailable from current position",
        "gambit_tip_locked": "{desc} ({eco}) — Locked (click to unlock)",

        # Settings drawer: 2x2 actions
        "btn_auto_detect": "Auto Detect",
        "btn_detecting": "Scanning...",
        "btn_manual_select": "Manual Select",
        "btn_flip_side": "Flip Side",
        "btn_new_game": "New Game",
        "tip_auto_detect": "Auto-detect chessboard on screen ({mod}R)",
        "tip_manual_select": "Drag or click two corners to select the board",
        "tip_flip_side": "Switch perspective (Current: {side})",
        "tip_new_game": "New Game / Instant Resync ({mod}N)",

        # Slim permission footer note (only inside drawer when needed)
        "perm_screen_note": "Screen Recording permission disabled (System Settings › Privacy)",
        "perm_ax_note": "Accessibility permission required for global shortcuts",

        # Calibration overlay
        "cal_hint_initial": "Drag from top-left to bottom-right of the board, or click 2 corners  ·  ESC: Cancel",
        "cal_hint_second": "First corner marked — click the opposite corner  ·  ESC: Cancel",

        # Stockfish Setup Dialog
        "sf_title": "Chessinyo — Stockfish Required",
        "sf_heading": "Stockfish engine not found",
        "sf_body_macos": (
            "Chessinyo needs the Stockfish chess engine to analyze positions.\n"
            "Install it via Homebrew (brew install stockfish), download it from stockfishchess.org, "
            "or select an existing binary below."
        ),
        "sf_body_other": (
            "Chessinyo needs the Stockfish chess engine to analyze positions.\n"
            "Download Stockfish from stockfishchess.org or browse to select an existing binary below."
        ),
        "sf_btn_browse": "Browse...",
        "sf_btn_download": "Download Stockfish",
        "sf_btn_retry": "Retry Auto-Detect",
        "sf_btn_quit": "Quit",
        "sf_browse_title": "Select Stockfish Binary",
        "sf_invalid_binary": "Selected file is not a valid Stockfish UCI binary: {error}",
        "sf_not_found_retry": "Stockfish still not found in system PATH or standard locations.",
    },
    "tr": {
        # Mini Bar controls
        "live": "Canlı",
        "arrows": "Oklar",
        "settings_tip": "Ayarlar",
        "close_tip": "Chessinyo'yu Kapat",
        "live_tip": "Canlı İzleme: Açık / Duraklat ({mod}P)",
        "arrows_tip": "Okları Göster / Gizle ({mod}H)",

        # Status text (compact for Mini Bar)
        "status_no_board": "Tahta seçilmedi",
        "status_waiting_board": "Tahta bekleniyor",
        "status_your_turn": "Sıra sizde · {side}",
        "status_opponent_turn": "Rakip · {side}",
        "status_turn_only": "Sıra: {side}",
        "status_game_over": "Oyun bitti ({result})",
        "status_detecting": "Aranıyor...",
        "status_board_not_found": "Tahta bulunamadı",
        "status_no_screen_perm": "Ekran izni gerekli",
        "status_no_undo": "Geri alınacak hamle yok",
        "status_engine_error": "Motor hatası: {error}",

        # Sides
        "side_white": "Beyaz",
        "side_black": "Siyah",

        # Settings drawer: Play Style
        "style_normal": "Normal",
        "style_aggressive": "Agresif",
        "style_normal_tip": "Normal Mod: En iyi 3 dengeli hamle (Matta tek mor ok)",
        "style_aggressive_tip": "Agresif / Şov Modu: Parlak feda (Turkuaz) ve Gambit (Turuncu)",

        # Settings drawer: Analysis Speed
        "speed_fast": "Hızlı",
        "speed_balanced": "Dengeli",
        "speed_deep": "Derin",
        "speed_fast_tip": "Hızlı (3 dk Blitz) — 0.15s",
        "speed_balanced_tip": "Dengeli (5 dk Blitz) — 0.25s",
        "speed_deep_tip": "Derin Analiz — 0.50s",

        # Settings drawer: Human Mode
        "human_mode": "Doğal Mod",
        "human_mode_desc": "Doğal hamle seçimi ve insansı ok gecikmesi",
        "human_mode_on": "AÇIK",
        "human_mode_off": "KAPALI",

        # Settings drawer: Language
        "lang_en_tip": "Switch interface language to English",
        "lang_tr_tip": "Arayüz dilini Türkçe yap",

        # Drawer tabs & Gambits panel
        "tab_settings": "Ayarlar",
        "tab_gambits": "Gambitler",
        "gambit_group_white": "BEYAZ",
        "gambit_group_black": "SİYAH",
        "gambit_clear": "Temizle",
        "gambit_clear_tip": "Kilitli gambiti kaldır",
        "gambit_status_none": "Tuzak hattı kilitlemek için bir gambit seçin",
        "gambit_status_in_book": "{name} • Kitap",
        "gambit_status_in_book_note": "{name} • Kitap · {note}",
        "gambit_status_out_of_book": "{name} • Kitap bitti (Agresif Motor)",
        "gambit_note_win_short": "Kazanma %{pct}",
        "gambit_note_win_full": "Kazanma %{pct} ({games} oyun)",
        "gambit_note_main_line": "Ana varyant",
        "gambit_note_sideline": "Yan varyant",
        "gambit_empty_book": "Gambit kitabı bulunamadı",
        "gambit_tip_available": "{desc} ({eco})",
        "gambit_tip_unavailable": "{desc} ({eco}) — Mevcut konumdan uygulanamaz",
        "gambit_tip_locked": "{desc} ({eco}) — Kilitli (kaldırmak için tıklayın)",

        # Settings drawer: 2x2 actions
        "btn_auto_detect": "Otomatik Bul",
        "btn_detecting": "Aranıyor...",
        "btn_manual_select": "Elle Seç",
        "btn_flip_side": "Taraf Değiştir",
        "btn_new_game": "Yeni Oyun",
        "tip_auto_detect": "Tahtayı Otomatik Bul ({mod}R)",
        "tip_manual_select": "Tahtayı sürükleyerek veya 2 köşeye tıklayarak seç",
        "tip_flip_side": "Taraf Değiştir (Şu an: {side})",
        "tip_new_game": "Yeni Oyun / Yeniden Senkronize Et ({mod}N)",

        # Slim permission footer note (only inside drawer when needed)
        "perm_screen_note": "Ekran Kaydı izni kapalı (Sistem Ayarları › Gizlilik)",
        "perm_ax_note": "Global kısayollar için Erişilebilirlik izni gerekli",

        # Calibration overlay
        "cal_hint_initial": "Satranç tahtasının sol-üstünden sağ-altına sürükleyin veya 2 köşeye tıklayın  ·  ESC: İptal",
        "cal_hint_second": "İlk köşe işaretlendi — karşı köşeye tıklayın  ·  ESC: İptal",

        # Stockfish Setup Dialog
        "sf_title": "Chessinyo — Stockfish Gerekli",
        "sf_heading": "Stockfish motoru bulunamadı",
        "sf_body_macos": (
            "Chessinyo analiz yapabilmek için Stockfish satranç motoruna ihtiyaç duyar.\n"
            "Homebrew ile kurabilir (brew install stockfish), stockfishchess.org adresinden indirebilir "
            "veya aşağıdan mevcut Stockfish dosyasını seçebilirsiniz."
        ),
        "sf_body_other": (
            "Chessinyo analiz yapabilmek için Stockfish satranç motoruna ihtiyaç duyar.\n"
            "stockfishchess.org adresinden indirebilir veya aşağıdan mevcut Stockfish dosyasını seçebilirsiniz."
        ),
        "sf_btn_browse": "Gözat...",
        "sf_btn_download": "Stockfish İndir",
        "sf_btn_retry": "Tekrar Ara",
        "sf_btn_quit": "Çıkış",
        "sf_browse_title": "Stockfish Dosyasını Seç",
        "sf_invalid_binary": "Seçilen dosya geçerli bir Stockfish UCI motoru değil: {error}",
        "sf_not_found_retry": "Stockfish sistem PATH veya standart konumlarda hala bulunamadı.",
    },
}


def tr(key: str, lang: str = DEFAULT_LANGUAGE, **kwargs: object) -> str:
    """Translate `key` for `lang`, falling back to English, with optional format args."""
    norm = normalize_language(lang)
    table = TRANSLATIONS.get(norm, TRANSLATIONS[DEFAULT_LANGUAGE])
    text = table.get(key) or TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
