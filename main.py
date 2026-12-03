"""Phase 1 interactive runner: auto board detection, Stockfish analysis, and transparent overlay."""

from __future__ import annotations

import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import chess
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from board_detector import BoardDetector, BoardRegion, ScreenInfo
from engine import DEFAULT_MULTIPV, DEFAULT_TIME_LIMIT, MoveSuggestion, StockfishEngine
from overlay import ArrowOverlay, suggestions_to_arrows


def parse_user_move(board: chess.Board, raw_text: str) -> chess.Move:
    """Parse either SAN (e.g. 'e4', 'Nf3', 'O-O') or UCI (e.g. 'e2e4', 'g1f3') move."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Boş hamle girişi.")

    # Normalize zero-based castling notation (0-0 -> O-O)
    san_candidate = text.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    try:
        return board.parse_san(san_candidate)
    except ValueError:
        pass

    try:
        uci_move = chess.Move.from_uci(text.lower())
    except ValueError as exc:
        raise ValueError(f"Geçersiz hamle biçimi: '{text}' (SAN örn. e4, Nf3 veya UCI örn. e2e4)") from exc

    if uci_move not in board.legal_moves:
        raise ValueError(f"Yasal olmayan hamle: '{text}'")
    return uci_move


class Phase1Controller:
    """Coordinates board state, screen detection, background Stockfish analysis, and overlay signals."""

    def __init__(
        self,
        overlay: ArrowOverlay,
        detector: BoardDetector,
        engine: StockfishEngine,
    ) -> None:
        self.overlay = overlay
        self.detector = detector
        self.engine = engine

        self.board = chess.Board()
        self.perspective: str = "w"
        self.region: Optional[BoardRegion] = None
        self.last_suggestions: List[MoveSuggestion] = []

        self._state_lock = threading.Lock()
        self._analysis_seq: int = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stockfish-worker")
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()
        self.overlay.clear_arrows()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.engine.close()
        self.overlay.request_quit()

    def detect_board(self) -> Optional[BoardRegion]:
        """Run automatic chessboard detection and update overlay monitor geometry if found."""
        print("\n[Tarama] Ekranda 8x8 satranç tahtası aranıyor...")
        region = self.detector.detect()
        with self._state_lock:
            self.region = region

        if region is None:
            self.overlay.clear_arrows()
            print(
                "[Uyarı] Ekranda satranç tahtası bulunamadı.\n"
                "  • Chess.com (veya satranç tahtası) ekranda görünür olduğundan emin olun.\n"
                "  • macOS kullanıyorsanız Sistem Ayarları > Gizlilik ve Güvenlik > Ekran Kaydı\n"
                "    izninin kullandığınız terminal uygulaması için açık olduğunu doğrulayın.\n"
                "  • Tekrar denemek için 'r', çıkmak için 'q' yazın."
            )
            return None

        self.overlay.cover_board_monitor(region)
        print(
            f"[Bulundu] Tahta konumu (mantıksal px): "
            f"x={region.x:.1f}, y={region.y:.1f}, w={region.width:.1f}, h={region.height:.1f} "
            f"| DPR: {region.device_pixel_ratio:.2f}x | Yakalama Ölçeği: {region.scale_x:.2f}x | Güven: {region.confidence:.2f}"
        )
        return region

    def schedule_analysis(self) -> None:
        """Analyze the current position on a background worker thread and update overlay arrows."""
        with self._state_lock:
            self._analysis_seq += 1
            seq = self._analysis_seq
            board_snapshot = self.board.copy(stack=False)
            has_region = self.region is not None

        if board_snapshot.is_game_over():
            with self._state_lock:
                self.last_suggestions = []
            self.overlay.clear_arrows()
            print(f"[Oyun Bitti] Sonuç: {board_snapshot.result()} ({board_snapshot.outcome().termination.name})")
            return

        if not has_region:
            self.overlay.clear_arrows()

        self._executor.submit(self._run_analysis_job, seq, board_snapshot)

    def _run_analysis_job(self, seq: int, board_snapshot: chess.Board) -> None:
        if self._stop_event.is_set():
            return
        try:
            suggestions = self.engine.analyze(
                board_snapshot,
                time_limit=DEFAULT_TIME_LIMIT,
                multipv=DEFAULT_MULTIPV,
            )
        except Exception as exc:
            if not self._stop_event.is_set():
                print(f"\n[Motor Hatası] Analiz başarısız: {exc}")
            return

        with self._state_lock:
            if seq != self._analysis_seq or self._stop_event.is_set():
                return
            self.last_suggestions = suggestions
            region = self.region
            perspective = self.perspective

        if region is not None and suggestions:
            arrows = suggestions_to_arrows(suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

        self._print_suggestions(board_snapshot, suggestions, region is not None)

    def _refresh_overlay_from_cache(self) -> None:
        with self._state_lock:
            region = self.region
            perspective = self.perspective
            suggestions = list(self.last_suggestions)

        if region is not None and suggestions:
            arrows = suggestions_to_arrows(suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        elif region is None:
            self.overlay.clear_arrows()

    @staticmethod
    def _print_suggestions(
        board: chess.Board,
        suggestions: List[MoveSuggestion],
        overlay_active: bool,
    ) -> None:
        turn_label = "Beyaz" if board.turn == chess.WHITE else "Siyah"
        color_names = {1: "Yeşil", 2: "Sarı", 3: "Kırmızı"}
        if not suggestions:
            print(f"\n[Analiz | Sıra: {turn_label}] Hamle önerisi yok.")
            return
        parts = [
            f"{s.rank}.{color_names.get(s.rank, '?')}: {s.san} ({s.uci}, {s.format_score()})"
            for s in suggestions
        ]
        suffix = "" if overlay_active else " [Overlay beklemede — tahta bulunamadı]"
        print(f"\n[Analiz | Sıra: {turn_label}] " + " | ".join(parts) + suffix)

    @staticmethod
    def _print_help() -> None:
        print(
            "\nKomutlar:\n"
            "  <hamle>  : SAN (e4, Nf3, O-O) veya UCI (e2e4, g1f3) hamle gir\n"
            "  w / b    : Tahta yönünü seç (w: Beyaz altta, b: Siyah altta)\n"
            "  u        : Son hamleyi geri al\n"
            "  n        : Yeni oyun başlat\n"
            "  r        : Ekranda tahtayı yeniden bul\n"
            "  h        : Komut listesini göster\n"
            "  q        : Çıkış"
        )

    def run_cli_loop(self) -> None:
        """Interactive terminal loop running on a background thread while Qt runs on main thread."""
        try:
            print("=" * 64)
            print("  Satranç Analiz Overlay Asistanı — Faz 1 Test Arayüzü")
            print("=" * 64)
            print(f"[Motor] Stockfish hazır: {self.engine.path}")

            # 1. Startup auto board detection with retry loop if not found
            while not self._stop_event.is_set():
                found = self.detect_board()
                if found is not None:
                    break
                try:
                    choice = input("\nTekrar dene [r] / Devam et [Enter] / Çık [q]: ").strip().lower()
                except EOFError:
                    self.stop()
                    return
                if choice == "q":
                    self.stop()
                    return
                if choice == "r":
                    continue
                break

            # 2. Perspective choice
            try:
                side_in = input("\nTahta yönü seçin — Beyaz altta [w] / Siyah altta [b] (varsayılan: w): ").strip().lower()
            except EOFError:
                self.stop()
                return
            if side_in == "q":
                self.stop()
                return
            if side_in in ("w", "b"):
                with self._state_lock:
                    self.perspective = side_in
            print(f"[Yön] {'Beyaz altta (w)' if self.perspective == 'w' else 'Siyah altta (b)'}")

            self._print_help()
            self.schedule_analysis()

            # 3. Main interactive command loop
            while not self._stop_event.is_set():
                with self._state_lock:
                    turn_str = "W" if self.board.turn == chess.WHITE else "B"
                    ply = self.board.ply()
                    persp = self.perspective
                prompt = f"\n[{turn_str} | ply:{ply} | yön:{persp}] Hamle/Komut > "

                try:
                    raw = input(prompt).strip()
                except EOFError:
                    break

                if not raw:
                    continue

                cmd = raw.lower()
                if cmd == "q":
                    break
                if cmd in ("h", "?"):
                    self._print_help()
                    continue
                if cmd in ("w", "b"):
                    with self._state_lock:
                        self.perspective = cmd
                    print(f"[Yön] {'Beyaz altta (w)' if cmd == 'w' else 'Siyah altta (b)'}")
                    self._refresh_overlay_from_cache()
                    continue
                if cmd == "r":
                    region = self.detect_board()
                    if region is not None:
                        if self.last_suggestions:
                            self._refresh_overlay_from_cache()
                        else:
                            self.schedule_analysis()
                    continue
                if cmd == "n":
                    with self._state_lock:
                        self.board.reset()
                        self.last_suggestions = []
                    print("[Yeni Oyun] Tahta başlangıç konumuna sıfırlandı.")
                    self.schedule_analysis()
                    continue
                if cmd == "u":
                    with self._state_lock:
                        if not self.board.move_stack:
                            print("[Bilgi] Geri alınacak hamle yok.")
                            continue
                        undone = self.board.pop()
                    print(f"[Geri Alındı] {undone.uci()}")
                    self.schedule_analysis()
                    continue

                # Otherwise treat input as a chess move (SAN or UCI)
                with self._state_lock:
                    try:
                        move = parse_user_move(self.board, raw)
                        san_label = self.board.san(move)
                        self.board.push(move)
                    except ValueError as exc:
                        print(f"[Hata] {exc}")
                        continue

                print(f"[Hamle] {san_label} ({move.uci()})")
                self.schedule_analysis()
        finally:
            self.stop()


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    primary = app.primaryScreen()
    dpr = float(primary.devicePixelRatio()) if primary is not None else 1.0
    qt_screens = [
        ScreenInfo(
            left=scr.geometry().x(),
            top=scr.geometry().y(),
            width=scr.geometry().width(),
            height=scr.geometry().height(),
            device_pixel_ratio=float(scr.devicePixelRatio()),
        )
        for scr in app.screens()
    ]

    try:
        engine = StockfishEngine(time_limit=DEFAULT_TIME_LIMIT, multipv=DEFAULT_MULTIPV)
        engine.start()
    except FileNotFoundError as exc:
        print(f"[Hata] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[Hata] Stockfish başlatılamadı: {exc}", file=sys.stderr)
        return 1

    detector = BoardDetector(device_pixel_ratio=dpr, qt_screens=qt_screens)
    overlay = ArrowOverlay()
    overlay.show()

    controller = Phase1Controller(overlay=overlay, detector=detector, engine=engine)

    # Allow Ctrl+C in terminal to cleanly terminate Qt event loop
    def _handle_sigint(_signum, _frame) -> None:
        print("\n[Çıkış] Kapatılıyor...")
        controller.stop()

    signal.signal(signal.SIGINT, _handle_sigint)
    sig_timer = QTimer()
    sig_timer.setInterval(200)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()

    cli_thread = threading.Thread(target=controller.run_cli_loop, name="cli-loop", daemon=True)
    cli_thread.start()

    exit_code = app.exec()
    controller.stop()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
