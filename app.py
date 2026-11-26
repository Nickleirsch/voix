"""Voix: a transcript-first audio editor.

Edit the audio by editing the words. Select words (click, drag, double-click, or
drag on the waveform) and press Delete to remove them; press it again to restore.
Playback skips removed words, and Export renders only what's left.
"""
import json
import os
import sys
import time
import traceback
from bisect import bisect_right
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QTextBlockFormat, QTextCharFormat, QTextCursor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import audioio
from model import (
    Paragraph,
    Transcript,
    Word,
    envelope,
    paragraphs_from_words,
    kept_text,
    refine_word_times,
    render_kept,
    words_from_whisper_json,
)

# ---------------------------------------------------------------- palette --
BG = "#0d1117"
PANEL = "#12161c"
PANEL_ALT = "#161b22"
BORDER = "#232a34"
TEXT = "#e6edf3"
TEXT_DIM = "#8b98a5"
TEXT_FAINT = "#56626f"
ACCENT = "#5fb3ff"
ACCENT_DIM = "#2d6ea6"
DANGER = "#ff7b72"
WAVE = "#7fd6ff"
PLAYHEAD = "#ffd166"
SELECT_BG = "#1f3d63"
PLAY_BG = "#5c4a12"
PLAY_TEXT = "#fff1c2"
SEL_RGBA = (95, 179, 255, 55)
CUT_RGBA = (255, 90, 90, 60)
HANDLE = "#ff9f7a"
MIN_VIEW_S = 0.05      # closest zoom: 50 ms across the waveform
APP_DIR = Path(__file__).resolve().parent
ICON_PATH = APP_DIR / "assets" / "voix.ico"
APP_ID = "Voix.Editor"  # Windows groups the window under this identity, not python.exe
DETAIL_MAX_S = 60.0    # below this visible span, the waveform is recomputed from the samples
WAVE_RGBA = (127, 214, 255, 120)

STYLESHEET = f"""
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}
QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER};
           padding: 6px 8px; spacing: 6px; }}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 4px 8px; }}
QStatusBar {{ background: {PANEL}; color: {TEXT_DIM}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}
QPushButton {{ background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER};
              border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ background: #1c2330; border-color: {ACCENT_DIM}; }}
QPushButton:pressed {{ background: {ACCENT_DIM}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; border-color: {BORDER}; background: {PANEL}; }}
QPushButton#primary {{ background: {ACCENT_DIM}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT}; color: #04101c; }}
QPushButton:checked {{ background: {ACCENT_DIM}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; height: 14px;
                             margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_DIM}; border-radius: 2px; }}
QTextEdit {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER};
            border-radius: 8px; padding: 14px 18px; selection-background-color: {ACCENT_DIM}; }}
QSplitter::handle {{ background: {BG}; }}
QProgressBar {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 4px;
               max-height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QLabel#hint {{ color: {TEXT_DIM}; font-size: 12px; padding: 0 4px; }}
QLabel#dim {{ color: {TEXT_DIM}; }}
"""

SHORTCUTS_HELP = """\
Transcript
  Click a word           Select it and play from there
  Drag / double-click    Select several words
  Enter                  Play from the caret's word
  Arrow keys             Move the caret (selects that word)
  Delete / Backspace / X Remove selected words; press again to restore
  Ctrl+Z / Ctrl+Y        Undo / redo

Playback
  Space                  Play / pause (removed words are skipped)
  Alt+Left / Alt+Right  Seek 5 seconds
  Ctrl+K                 Toggle skip cuts on / off
  Esc                    Clear selection

Waveform
  Drag                   Select a time range (selects the words in it)
  Click                  Select the word under the cursor and seek
  Ctrl+= / Ctrl+-        Zoom in / out (Ctrl+0 fits the file)
  Mouse wheel            Zoom

Files
  Ctrl+O  Open     Ctrl+T  Transcribe
  Ctrl+E  Export audio     Ctrl+Shift+E  Export transcript (.txt)

Edits and the transcript are saved automatically in the cache folder (see README)."""


def fmt_clock(s: float) -> str:
    s = max(0.0, s)
    m = int(s // 60)
    return f"{m:02d}:{s - m * 60:04.1f}"


def fmt_stamp(s: float) -> str:
    s = int(max(0.0, s))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_hms(s: float) -> str:
    s = int(round(max(0.0, s)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


# ------------------------------------------------------------ background --

class Task(QThread):
    """Runs job(progress) off the GUI thread. progress(-1) = indeterminate, 0..100 = determinate."""
    progress = Signal(int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self._job = job

    def run(self):
        try:
            result = self._job(self.progress.emit)
        except Exception as e:  # surface everything to the UI
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")
            return
        self.succeeded.emit(result)


# ------------------------------------------------------------- transcript --

class TranscriptView(QTextEdit):
    wordClicked = Signal(int)  # char position: click or Enter. Selects and seeks.
    caretMoved = Signal(int)   # arrow keys without shift. Selects only.

    _CARET_KEYS = (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                   Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFont(QFont("Segoe UI", 12))
        self.setPlaceholderText(
            "Open an audio file (Ctrl+O), then Transcribe (Ctrl+T).\n\n"
            "Once transcribed, you edit the audio by editing these words."
        )

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if e.button() == Qt.MouseButton.LeftButton and not self.textCursor().hasSelection():
            self.wordClicked.emit(self.textCursor().position())

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.wordClicked.emit(self.textCursor().position())
            return
        super().keyPressEvent(e)
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if k in self._CARET_KEYS and not shift and not self.textCursor().hasSelection():
            self.caretMoved.emit(self.textCursor().position())


class _WaveBox(pg.ViewBox):
    """Left-drag selects a time range. A plain left click is reported separately."""
    DRAG_PX = 4

    def __init__(self):
        super().__init__()
        self.setMouseEnabled(x=True, y=False)
        self.on_range = None   # (a, b, finished)
        self.on_click = None   # (x)

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.on_click:
            ev.accept()
            self.on_click(self.mapSceneToView(ev.scenePos()).x())
            return
        super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.MouseButton.LeftButton:
            super().mouseDragEvent(ev, axis=axis)
            return
        ev.accept()
        x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
        x1 = self.mapSceneToView(ev.scenePos()).x()
        d = ev.scenePos() - ev.buttonDownScenePos()
        if (d.x() ** 2 + d.y() ** 2) ** 0.5 < self.DRAG_PX:
            return
        if self.on_range:
            self.on_range(min(x0, x1), max(x0, x1), ev.isFinish())


class WaveView(pg.PlotWidget):
    def __init__(self):
        self.box = _WaveBox()
        super().__init__(viewBox=self.box)
        self.setBackground(PANEL)
        self.setMenuEnabled(False)
        self.showGrid(x=True, y=False, alpha=0.12)
        self.hideAxis("left")
        self.setLabel("bottom", "Time", units="s")
        self.setMinimumHeight(140)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # The envelope is drawn as two fills-to-zero (max above, min below) in the same
        # colour. Audio buckets always straddle zero after clamping, so the union is the band.
        brush = pg.mkBrush(*WAVE_RGBA)
        self._cmax = pg.PlotDataItem(pen=None, fillLevel=0, brush=brush)
        self._cmin = pg.PlotDataItem(pen=None, fillLevel=0, brush=brush)
        self.addItem(self._cmax)
        self.addItem(self._cmin)

        self._playhead = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(PLAYHEAD, width=2))
        self.addItem(self._playhead)

        self._sel = pg.LinearRegionItem(values=(0, 0), brush=pg.mkBrush(*SEL_RGBA), movable=False)
        self._sel.setZValue(-4)
        self._sel.hide()
        self.addItem(self._sel)

        self._cut_items: List[pg.LinearRegionItem] = []
        self._handles = {}     # edge key -> draggable InfiniteLine
        self.on_edge = None    # (key, time) when a handle is released
        self._duration = 1.0
        self.on_view_changed = None
        self.box.sigXRangeChanged.connect(self._view_changed)

    def set_envelope(self, t, mn, mx):
        """Draw a min/max band. Both curves fill to zero: audio buckets straddle zero,
        so the union of the two fills is the band."""
        self._cmax.setData(t, np.maximum(mx, 0.0))
        self._cmin.setData(t, np.minimum(mn, 0.0))

    def set_wave(self, t, mn, mx, duration: float):
        self._duration = max(duration, MIN_VIEW_S * 2)
        self.set_envelope(t, mn, mx)
        peak = float(max(np.abs(mx).max(initial=0.0), np.abs(mn).max(initial=0.0), 1e-3)) * 1.1
        self.box.setLimits(xMin=0, xMax=self._duration, minXRange=MIN_VIEW_S, maxXRange=self._duration)
        self.setYRange(-peak, peak, padding=0)
        self.fit()

    def view_range(self):
        return tuple(self.box.viewRange()[0])

    def is_zoomed(self) -> bool:
        x0, x1 = self.view_range()
        return (x1 - x0) < self._duration * 0.98

    def fit(self):
        self.setXRange(0, self._duration, padding=0)

    def zoom(self, factor: float, center: Optional[float] = None):
        """factor < 1 zooms in. Keeps `center` fixed on screen when it is visible."""
        x0, x1 = self.view_range()
        w = x1 - x0
        c = center if (center is not None and x0 <= center <= x1) else (x0 + x1) / 2
        nw = min(max(w * factor, MIN_VIEW_S), self._duration)
        nx0 = c - (c - x0) * (nw / w)
        nx1 = nx0 + nw
        if nx0 < 0:
            nx0, nx1 = 0.0, nw
        if nx1 > self._duration:
            nx1 = self._duration
            nx0 = nx1 - nw
        self.setXRange(nx0, nx1, padding=0)

    def follow(self, t: float):
        """Pan just enough to keep t on screen, with it sitting a fifth of the way in."""
        x0, x1 = self.view_range()
        w = x1 - x0
        if t < x0 or t > x1 - 0.1 * w:
            nx0 = min(max(0.0, t - 0.2 * w), self._duration - w)
            self.setXRange(nx0, nx0 + w, padding=0)

    def _view_changed(self, *_):
        if self.on_view_changed:
            self.on_view_changed()

    def set_cuts(self, spans):
        for it in self._cut_items:
            self.removeItem(it)
        self._cut_items = []
        for a, b in spans:
            r = pg.LinearRegionItem(values=(a, b), brush=pg.mkBrush(*CUT_RGBA), movable=False)
            r.setZValue(-5)
            self.addItem(r)
            self._cut_items.append(r)

    def set_handles(self, handles):
        """One draggable line per cut border. Existing lines are moved, not recreated,
        so a line can finish its own drag without being deleted underneath it."""
        keep = set()
        for key, t in handles:
            line = self._handles.get(key)
            if line is None:
                line = pg.InfiniteLine(pos=t, angle=90, movable=True,
                                       pen=pg.mkPen(HANDLE, width=2),
                                       hoverPen=pg.mkPen("#ffffff", width=3))
                line.setZValue(3)
                line.sigPositionChangeFinished.connect(lambda ln, k=key: self._edge_released(k, ln))
                self.addItem(line)
                self._handles[key] = line
            else:
                line.blockSignals(True)
                line.setPos(t)
                line.blockSignals(False)
            keep.add(key)
        for key in list(self._handles):
            if key not in keep:
                self.removeItem(self._handles.pop(key))

    def _edge_released(self, key, line):
        if self.on_edge:
            self.on_edge(key, float(line.value()))

    def set_selection(self, a: Optional[float], b: Optional[float] = None):
        if a is None or b is None:
            self._sel.hide()
        else:
            self._sel.setRegion((a, b))
            self._sel.show()

    def set_playhead(self, t: float):
        self._playhead.setPos(t)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Voix")
        self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.resize(1280, 840)
        self.setStyleSheet(STYLESHEET)
        pg.setConfigOptions(antialias=True)

        # Audio state
        self.source: Optional[str] = None
        self.play_path: Optional[str] = None
        self.samples: Optional[np.ndarray] = None
        self.sr = 0
        self.duration = 0.0

        # Transcript state
        self.tr = Transcript()
        self.paragraphs: List[Paragraph] = []
        self.selected: Set[int] = set()
        self.play_idx = -1
        self._want_play = False          # what the user last asked for
        self._last_resume = 0.0
        self.skip_cuts = True            # False: deleted audio plays normally
        self._full_env = None            # whole-file envelope, used when zoomed out
        self.detail_timer = QTimer(self)
        self.detail_timer.setSingleShot(True)
        self.detail_timer.setInterval(30)
        self.detail_timer.timeout.connect(self._update_detail)
        self._cstart: List[int] = []     # char offset of each word in the view
        self._cend: List[int] = []
        self._pstart: List[int] = []     # char offset of each paragraph block
        self._guard = False              # suppresses our own cursor-change handling
        self._task: Optional[Task] = None

        # Formats
        self._f_normal = QTextCharFormat()
        self._f_normal.setForeground(QColor(TEXT))
        self._f_deleted = QTextCharFormat()
        self._f_deleted.setForeground(QColor(TEXT_FAINT))
        self._f_deleted.setFontStrikeOut(True)
        self._f_stamp = QTextCharFormat()
        self._f_stamp.setForeground(QColor(TEXT_FAINT))

        # Player
        self.audio_out = QAudioOutput()
        self.player = QMediaPlayer()
        self.player.setAudioOutput(self.audio_out)
        self.tick = QTimer(self)
        self.tick.setInterval(16)
        self.tick.timeout.connect(self._on_tick)

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(600)
        self.save_timer.timeout.connect(self.save_project)

        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._build_actions()
        self._wire()
        self._refresh_ui()

    # ------------------------------------------------------------- layout --

    def _button(self, text, fn, tip, primary=False) -> QPushButton:
        b = QPushButton(text)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep focus in the transcript so Space/Delete work
        if primary:
            b.setObjectName("primary")
        b.clicked.connect(lambda _=False, f=fn: f())
        return b

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(tb)

        self.btn_open = self._button("Open", self.open_audio, "Open audio (Ctrl+O)")
        self.btn_transcribe = self._button("Transcribe", self.transcribe, "Transcribe with whisper.cpp (Ctrl+T)")
        self.btn_play = self._button("▶  Play", self.toggle_play, "Play / pause (Space)", primary=True)
        self.btn_delete = self._button(
            "Delete / Restore", self.toggle_delete,
            "Remove the selected words, or restore them if already removed (Delete)")
        self.btn_undo = self._button("↺ Undo", self.undo, "Undo (Ctrl+Z)")
        self.btn_redo = self._button("↻ Redo", self.redo, "Redo (Ctrl+Y)")
        self.btn_export_audio = self._button("Export audio", self.export_audio, "Render the kept audio to WAV (Ctrl+E)")
        self.btn_export_text = self._button("Export text", self.export_text,
                                            "Save the kept words as a .txt (Ctrl+Shift+E)")

        for b in (self.btn_open, self.btn_transcribe):
            tb.addWidget(b)
        tb.addSeparator()
        tb.addWidget(self.btn_play)
        tb.addWidget(self.btn_delete)
        tb.addWidget(self.btn_undo)
        tb.addWidget(self.btn_redo)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addWidget(self.btn_export_audio)
        tb.addWidget(self.btn_export_text)

        self.addToolBarBreak()
        tb2 = QToolBar("View")
        tb2.setMovable(False)
        tb2.setFloatable(False)
        self.addToolBar(tb2)
        self.btn_zoom_out = self._button("Zoom −", lambda: self._zoom(1.5), "Zoom out (Ctrl+-)")
        self.btn_zoom_in = self._button("Zoom +", lambda: self._zoom(1 / 1.5), "Zoom in (Ctrl+=)")
        self.btn_zoom_fit = self._button("Fit", lambda: self.wave.fit(), "Show the whole file (Ctrl+0)")
        self.btn_skip = QPushButton("✂  Skip cuts: on")
        self.btn_skip.setCheckable(True)
        self.btn_skip.setChecked(True)
        self.btn_skip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_skip.setToolTip("On: playback jumps over deleted segments. Off: they play normally (Ctrl+K)")
        self.btn_skip.toggled.connect(self._on_skip_toggled)
        for b in (self.btn_zoom_out, self.btn_zoom_in, self.btn_zoom_fit):
            tb2.addWidget(b)
        tb2.addSeparator()
        tb2.addWidget(self.btn_skip)


    def _build_body(self):
        self.wave = WaveView()
        self.view = TranscriptView()

        hint = QLabel(
            "Click a word to play from it  ·  drag or double-click to select  ·  "
            "Delete removes the selection  ·  Delete again restores  ·  F1 for all shortcuts"
        )
        hint.setObjectName("hint")

        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        ml.addWidget(hint)
        ml.addWidget(self.view, 1)

        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.wave)
        split.addWidget(mid)
        split.setSizes([260, 560])

        wrap = QWidget()
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(12, 12, 12, 10)
        wl.addWidget(split)
        self.setCentralWidget(wrap)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.status_lbl = QLabel("Open an audio file to begin.")
        self.status_lbl.setObjectName("dim")
        sb.addWidget(self.status_lbl, 1)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(200)
        self.progress.setVisible(False)
        sb.addPermanentWidget(self.progress)

        self.stats_lbl = QLabel("")
        self.stats_lbl.setStyleSheet(f"color: {TEXT}; padding: 0 10px;")
        sb.addPermanentWidget(self.stats_lbl)

        self.time_lbl = QLabel("00:00.0 / 00:00.0")
        self.time_lbl.setStyleSheet(f"color: {TEXT}; font-family: Consolas, monospace; padding: 0 6px;")
        sb.addPermanentWidget(self.time_lbl)

    def _build_actions(self):
        def add(name, keys, fn):
            a = QAction(name, self)
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            a.triggered.connect(lambda _=False, f=fn: f())
            self.addAction(a)

        add("Open", ["Ctrl+O"], self.open_audio)
        add("Transcribe", ["Ctrl+T"], self.transcribe)
        add("Export audio", ["Ctrl+E"], self.export_audio)
        add("Export text", ["Ctrl+Shift+E"], self.export_text)
        add("Play / pause", ["Space"], self.toggle_play)
        add("Delete / restore", ["Delete", "Backspace", "X"], self.toggle_delete)
        add("Undo", ["Ctrl+Z"], self.undo)
        add("Redo", ["Ctrl+Y", "Ctrl+Shift+Z"], self.redo)
        add("Clear selection", ["Escape"], self.clear_selection)
        add("Seek back 5 s", ["Alt+Left"], lambda: self._seek_rel(-5.0))
        add("Seek forward 5 s", ["Alt+Right"], lambda: self._seek_rel(5.0))
        add("Shortcuts", ["F1"], self.show_help)
        add("Toggle skip cuts", ["Ctrl+K"], lambda: self.btn_skip.toggle())
        add("Zoom in", ["Ctrl+=", "Ctrl++"], lambda: self._zoom(1 / 1.5))
        add("Zoom out", ["Ctrl+-"], lambda: self._zoom(1.5))
        add("Zoom to fit", ["Ctrl+0"], lambda: self.wave.fit())

    def _wire(self):

        self.view.wordClicked.connect(self._on_word_clicked)
        self.view.caretMoved.connect(self._on_caret_moved)
        self.view.cursorPositionChanged.connect(self._on_text_cursor)

        self.wave.box.on_range = self._on_wave_range
        self.wave.box.on_click = self._on_wave_click
        self.wave.on_edge = self._on_edge_moved
        self.wave.on_view_changed = self.detail_timer.start

        self.player.playbackStateChanged.connect(self._on_state)
        self.player.mediaStatusChanged.connect(self._on_media_status)

    # ----------------------------------------------------------- helpers --

    def _say(self, msg: str):
        self.status_lbl.setText(msg)

    def _refresh_ui(self):
        loaded = self.play_path is not None
        busy = self._task is not None
        has_words = bool(self.tr.words)
        self.btn_open.setEnabled(not busy)
        self.btn_transcribe.setEnabled(loaded and not busy)
        self.btn_play.setEnabled(loaded)
        self.btn_delete.setEnabled(has_words)
        self.btn_undo.setEnabled(self.tr.can_undo)
        self.btn_redo.setEnabled(self.tr.can_redo)
        self.btn_export_audio.setEnabled(loaded and not busy)
        self.btn_export_text.setEnabled(has_words)
        if has_words:
            n = len(self.tr.words)
            kept = n - len(self.tr.deleted)
            before = fmt_hms(self.duration)
            after = fmt_hms(self.tr.kept_duration(self.duration))
            self.stats_lbl.setText(f"{kept}/{n} words  ·  {before} → {after}")
        else:
            self.stats_lbl.setText("")

    def _set_busy(self, on: bool):
        self.progress.setVisible(on)
        if on:
            self.progress.setRange(0, 0)
        self._refresh_ui()

    def _run(self, job, on_done, msg: str):
        if self._task is not None:
            self._say("Busy, wait for the current task to finish.")
            return
        t = Task(job, self)
        self._task = t
        self._say(msg)
        self._set_busy(True)
        t.progress.connect(self._on_task_progress)
        t.succeeded.connect(on_done)
        t.failed.connect(self._on_task_failed)
        t.finished.connect(lambda t=t: self._task_done(t))
        t.start()

    def _on_task_progress(self, p: int):
        if p < 0:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(p)

    def _task_done(self, t: Task):
        if self._task is t:
            self._task = None
            self._set_busy(False)

    def _on_task_failed(self, msg: str):
        first = msg.split("\n\n", 1)[0]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Voix")
        box.setText(first)
        box.setDetailedText(msg)
        box.exec()
        self._say("Something went wrong (see details).")

    # --------------------------------------------------------- open/load --

    def open_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open audio", "",
            "Audio files (*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.mp4 *.mkv *.webm);;All files (*.*)",
        )
        if not path:
            return
        if self.tr.words:
            self.save_project()

        def job(prog):
            prog(-1)
            play = audioio.decode(path, audioio.PLAY_SR)
            samples, sr = audioio.load_wav(play)
            return {"play": play, "samples": samples, "sr": sr}

        self._run(job, lambda r, p=path: self._on_audio_ready(p, r), "Decoding audio…")

    def _on_audio_ready(self, path: str, r: dict):
        self.source = path
        self.play_path = r["play"]
        self.samples = r["samples"]
        self.sr = int(r["sr"])
        self.duration = len(self.samples) / self.sr

        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(self.play_path))

        t, mn, mx = envelope(self.samples, self.sr)
        self._full_env = (t, mn, mx)
        self.wave.set_wave(t, mn, mx, self.duration)

        self.tr = Transcript()
        self.selected = set()
        self.paragraphs = []
        self.play_idx = -1

        restored = self._load_project()
        if not restored:
            self._render()
            self._say("Loaded. Press Transcribe (Ctrl+T) to get the words.")
        self._refresh_regions()
        self._update_playhead(0.0, follow=False)
        self._refresh_ui()

    def _load_project(self) -> bool:
        try:
            p = audioio.project_path(self.source)
            if not p.exists():
                return False
            data = json.loads(p.read_text(encoding="utf-8"))
            tr = Transcript.from_dict(data)
        except Exception:
            return False
        if not tr.words:
            return False
        self.tr = tr
        self._rebuild_paragraphs()
        self._render()
        self._say(f"Restored your transcript and edits ({len(tr.deleted)} words removed).")
        return True

    def save_project(self):
        if not self.source or not self.tr.words:
            return
        data = self.tr.to_dict()
        data.update({"version": 1, "source": self.source})
        try:
            p = audioio.project_path(self.source)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, p)
        except Exception as e:
            self._say(f"Could not save project: {e}")

    def _schedule_save(self):
        self.save_timer.start()

    # ----------------------------------------------------------- transcribe --

    def transcribe(self):
        if not self.source:
            return
        if self.tr.words and self.tr.deleted:
            ans = QMessageBox.question(
                self, "Voix",
                "Transcribing again replaces the transcript and your word edits. Continue?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        src = self.source

        def job(prog):
            prog(-1)
            asr = audioio.decode(src, audioio.ASR_SR)
            j = audioio.transcribe(asr, progress=prog)
            words = words_from_whisper_json(j)
            if not words:
                raise RuntimeError("Whisper returned no words for this audio.")
            prog(-1)
            samples, sr = audioio.load_wav(asr)
            return refine_word_times(words, samples, sr)  # snap word edges to measured speech

        self._run(job, self._on_transcribed, "Transcribing with whisper.cpp (local)…")

    def _on_transcribed(self, words: List[Word]):
        self.tr = Transcript(words)
        self.selected = set()
        self.play_idx = -1
        self._rebuild_paragraphs()
        self._render()
        self._refresh_regions()
        self._update_playhead(self._pos(), follow=False)
        self._refresh_ui()
        self._schedule_save()
        self._say(f"Transcribed {len(words)} words. Click a word to play from it; Delete to cut it.")

    # ------------------------------------------------------- rendering --

    def _rebuild_paragraphs(self):
        self.paragraphs = paragraphs_from_words(self.tr.words)

    def _render(self):
        """Build the transcript document: one block per paragraph, one char range per word."""
        self._guard = True
        try:
            v = self.view
            v.clear()
            n = len(self.tr.words)
            self._cstart = [0] * n
            self._cend = [0] * n
            self._pstart = []
            cur = QTextCursor(v.document())
            for pi, para in enumerate(self.paragraphs):
                bf = QTextBlockFormat()
                bf.setBottomMargin(12)
                if pi == 0:
                    cur.setBlockFormat(bf)
                else:
                    cur.insertBlock(bf)
                self._pstart.append(cur.position())
                cur.insertText(fmt_stamp(self.tr.words[para.first].start) + "   ", self._f_stamp)
                for i in range(para.first, para.last + 1):
                    if i > para.first:
                        cur.insertText(" ", self._f_normal)
                    self._cstart[i] = cur.position()
                    fmt = self._f_deleted if i in self.tr.deleted else self._f_normal
                    cur.insertText(self.tr.words[i].text, fmt)
                    self._cend[i] = cur.position()
            v.setExtraSelections([])
        finally:
            self._guard = False
        self._update_highlights()

    def _word_cursor(self, i: int) -> QTextCursor:
        c = QTextCursor(self.view.document())
        c.setPosition(self._cstart[i])
        c.setPosition(self._cend[i], QTextCursor.MoveMode.KeepAnchor)
        return c

    def _restyle(self, idxs: Set[int]):
        for i in idxs:
            if 0 <= i < len(self._cstart):
                c = self._word_cursor(i)
                c.setCharFormat(self._f_deleted if i in self.tr.deleted else self._f_normal)

    def _update_highlights(self):
        sels = []
        if self._cstart:
            for i in sorted(self.selected):
                s = QTextEdit.ExtraSelection()
                s.cursor = self._word_cursor(i)
                f = QTextCharFormat()
                f.setBackground(QColor(SELECT_BG))
                s.format = f
                sels.append(s)
            if 0 <= self.play_idx < len(self._cstart):
                s = QTextEdit.ExtraSelection()
                s.cursor = self._word_cursor(self.play_idx)
                f = QTextCharFormat()
                f.setBackground(QColor(PLAY_BG))
                f.setForeground(QColor(PLAY_TEXT))
                s.format = f
                sels.append(s)
        self.view.setExtraSelections(sels)

    def _refresh_regions(self):
        self.wave.set_cuts(self.tr.removed_spans())
        self.wave.set_handles(self.tr.handles())

    # ------------------------------------------------- mapping char <-> word --

    def _word_at_char(self, pos: int) -> int:
        if not self._pstart:
            return -1
        p = max(0, bisect_right(self._pstart, pos) - 1)
        para = self.paragraphs[p]
        if pos < self._cstart[para.first]:
            return para.first  # clicked a timestamp: that paragraph's first word
        i = bisect_right(self._cstart, pos, para.first, para.last + 1) - 1
        return min(max(i, para.first), para.last)

    def _words_for_chars(self, a: int, b: int) -> Set[int]:
        if not self._pstart:
            return set()
        lo = self._word_at_char(a)
        hi = self._word_at_char(b)
        if hi > lo and b <= self._cstart[hi]:
            hi -= 1
        return set(range(lo, hi + 1))

    # ------------------------------------------------------ selection --

    def _set_selection(self, idxs: Set[int], caret: bool = True):
        """Single entry point for changing the selected words. caret=True moves the
        text caret to the first selected word; caret=False keeps it where it is."""
        self.selected = {i for i in idxs if 0 <= i < len(self.tr.words)}
        self._guard = True
        try:
            if caret and self.selected and self._cstart:
                c = QTextCursor(self.view.document())
                c.setPosition(self._cstart[min(self.selected)])
                self.view.setTextCursor(c)
                self.view.ensureCursorVisible()
            elif self.view.textCursor().hasSelection():
                c = self.view.textCursor()
                c.clearSelection()
                self.view.setTextCursor(c)
        finally:
            self._guard = False
        self._update_highlights()

    def _on_text_cursor(self):
        if self._guard or not self._pstart:
            return
        tc = self.view.textCursor()
        if not tc.hasSelection():
            return
        self.wave.set_selection(None)
        self.selected = self._words_for_chars(tc.selectionStart(), tc.selectionEnd())
        self._update_highlights()

    def _on_word_clicked(self, pos: int):
        i = self._word_at_char(pos)
        if i < 0:
            return
        self.wave.set_selection(None)
        self._set_selection({i}, caret=False)
        self._seek(self.tr.words[i].start)

    def _on_caret_moved(self, pos: int):
        i = self._word_at_char(pos)
        if i >= 0:
            self.wave.set_selection(None)
            self._set_selection({i}, caret=False)

    def _on_wave_range(self, a: float, b: float, finished: bool):
        if not self.play_path:
            return
        self.wave.set_selection(a, b)
        if self.tr.words:
            self._set_selection(self.tr.words_in_range(a, b), caret=False)
        if finished:
            self._seek(a)

    def _on_wave_click(self, x: float):
        if not self.play_path:
            return
        self.wave.set_selection(None)
        i = self.tr.word_covering(x)
        self._set_selection({i} if i >= 0 else set(), caret=i >= 0)
        self._seek(x)

    def clear_selection(self):
        self.wave.set_selection(None)
        self._set_selection(set(), caret=False)

    # ----------------------------------------------------------- editing --

    def toggle_delete(self):
        if not self.tr.words:
            self._say("Transcribe first (Ctrl+T). Edits happen on words.")
            return
        if not self.selected:
            self._say("Select words first: click, drag, or double-click. Then Delete.")
            return
        sel = set(self.selected)
        changed = self.tr.toggle(sel)
        if not changed:
            return
        removed_now = sel <= self.tr.deleted
        self._after_edit(changed)
        if removed_now and len(sel) == 1:
            nxt = min(sel) + 1  # rapid editing: Delete, Delete, Delete walks forward
            if nxt < len(self.tr.words):
                self._set_selection({nxt}, caret=True)
        verb = "Removed" if removed_now else "Restored"
        self._say(f"{verb} {len(changed)} word(s).  Ctrl+Z to undo.")

    def undo(self):
        before = set(self.tr.deleted)
        if not self.tr.undo():
            self._say("Nothing to undo.")
            return
        self._after_edit(before ^ self.tr.deleted)
        self._say("Undone.")

    def redo(self):
        before = set(self.tr.deleted)
        if not self.tr.redo():
            self._say("Nothing to redo.")
            return
        self._after_edit(before ^ self.tr.deleted)
        self._say("Redone.")

    def _on_edge_moved(self, key, t: float):
        if not self.tr.words:
            return
        if self.tr.set_edge(key, t, self.duration):
            self._after_edit(set())
            self._say("Cut edge moved.  Ctrl+Z to undo.")

    def _after_edit(self, changed: Set[int]):
        self._restyle(changed)
        self._refresh_regions()
        self.selected = {i for i in self.selected if i < len(self.tr.words)}
        self._update_highlights()
        self._refresh_ui()
        self._schedule_save()

    # ----------------------------------------------------------- playback --

    def _pos(self) -> float:
        return self.player.position() / 1000.0

    def toggle_play(self):
        if not self.play_path:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._want_play = False
            self.player.pause()
        else:
            self._want_play = True
            t = self._pos()
            tgt = self.tr.skip_target(t) if (self.tr.words and self.skip_cuts) else None
            if tgt is not None:
                self.player.setPosition(int(tgt * 1000))
            self.player.play()

    def _on_media_status(self, status):
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._want_play = False

    def _on_state(self, *_):
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if not playing and self._want_play:
            # The player dropped out of playback without the user asking (a seek across
            # a cut can do this on some audio devices). Resume, but don't loop forever.
            now = time.monotonic()
            if now - self._last_resume > 0.5:
                self._last_resume = now
                self.player.play()
                return
            self._want_play = False
        self.btn_play.setText("❚❚  Pause" if playing else "▶  Play")
        if playing:
            self.tick.start()
        else:
            self.tick.stop()
            self._update_playhead(self._pos(), follow=False)

    def _on_tick(self):
        t = self._pos()
        if self.tr.words and self.skip_cuts:
            tgt = self.tr.skip_target(t)
            if tgt is not None:
                tgt += 0.003  # land just past the cut, not on its edge
                self.player.setPosition(int(tgt * 1000))  # jump over removed audio
                t = tgt
        if self.wave.is_zoomed():
            self.wave.follow(t)
        self._update_playhead(t, follow=True)

    def _zoom(self, factor: float):
        if self.samples is None:
            return
        center = self._pos() if self.play_path else None
        self.wave.zoom(factor, center)

    def _update_detail(self):
        """Recompute the envelope for the visible span so zoomed-in views show real detail."""
        if self.samples is None or self._full_env is None:
            return
        x0, x1 = self.wave.view_range()
        if x1 - x0 > DETAIL_MAX_S:
            self.wave.set_envelope(*self._full_env)
            return
        i0 = max(0, int(x0 * self.sr))
        i1 = min(len(self.samples), int(x1 * self.sr) + 1)
        if i1 - i0 < 4:
            return
        pts = int(min(4000, max(200, self.wave.width() * 2)))
        t, mn, mx = envelope(self.samples[i0:i1], self.sr, n_points=pts)
        self.wave.set_envelope(t + i0 / self.sr, mn, mx)

    def _on_skip_toggled(self, on: bool):
        self.skip_cuts = bool(on)
        self.btn_skip.setText("✂  Skip cuts: on" if on else "✂  Skip cuts: off")
        self._say("Playback skips deleted segments." if on
                  else "Playback plays deleted segments normally.")

    def _seek(self, t: float):
        if not self.play_path:
            return
        t = min(max(0.0, t), self.duration)
        self.player.setPosition(int(t * 1000))
        self._update_playhead(t, follow=True)

    def _seek_rel(self, d: float):
        self._seek(self._pos() + d)

    def _update_playhead(self, t: float, follow: bool):
        self.wave.set_playhead(t)
        self.time_lbl.setText(f"{fmt_clock(t)} / {fmt_clock(self.duration)}")
        idx = self.tr.word_at(t) if self.tr.words else -1
        if idx != self.play_idx:
            self.play_idx = idx
            self._update_highlights()
            if follow and idx >= 0:
                self._scroll_to_word(idx)

    def _scroll_to_word(self, idx: int):
        if not (0 <= idx < len(self._cstart)):
            return
        c = self._word_cursor(idx)
        c.clearSelection()
        r = self.view.cursorRect(c)
        vp = self.view.viewport().rect()
        if r.top() < vp.top() + 40 or r.bottom() > vp.bottom() - 40:
            bar = self.view.verticalScrollBar()
            bar.setValue(bar.value() + r.top() - vp.height() // 3)

    # ---------------------------------------------------------- export --

    def export_audio(self):
        if self.samples is None:
            return
        default = f"{Path(self.source).stem}_edited.wav" if self.source else "edited.wav"
        path, _ = QFileDialog.getSaveFileName(self, "Export audio", default, "WAV (*.wav)")
        if not path:
            return
        spans = self.tr.kept_spans(self.duration)
        samples, sr = self.samples, self.sr

        def job(prog):
            prog(-1)
            out = render_kept(samples, sr, spans)
            if out.size == 0:
                raise RuntimeError("Everything is removed, so there is nothing to export.")
            audioio.export_wav(path, out, sr)
            return path

        self._run(job, lambda p: self._say(f"Exported audio to {p}"), "Exporting audio…")

    def export_text(self):
        if not self.tr.words:
            return
        default = f"{Path(self.source).stem}_edited.txt" if self.source else "transcript.txt"
        path, _ = QFileDialog.getSaveFileName(self, "Export transcript", default, "Text (*.txt)")
        if not path:
            return
        Path(path).write_text(kept_text(self.tr.words, self.paragraphs, self.tr.deleted), encoding="utf-8")
        self._say(f"Exported transcript to {path}")

    # ------------------------------------------------------------ misc --

    def show_help(self):
        box = QMessageBox(self)
        box.setWindowTitle("Voix shortcuts")
        box.setText("Shortcuts")
        box.setInformativeText(SHORTCUTS_HELP)
        box.setStyleSheet(STYLESHEET)
        box.exec()

    def closeEvent(self, e):
        self.save_project()
        self.player.stop()
        super().closeEvent(e)


def main():
    if sys.platform == "win32":
        import ctypes
        # Must run before any window is created, or the taskbar keeps showing the Python icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(ICON_PATH)))
    app.setFont(QFont("Segoe UI", 10))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
