from __future__ import annotations

import html
import threading
from typing import Optional

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from speech_to_text.engine import VoskAdapter
from speech_to_text.session import SignifySession
from sign_panel import SignPanel
from speech_to_text.vad import SileroVAD

_STATUS_STYLES = {
    "idle": ("#e0e0e0", "#333333"),
    "loading": ("#cfe8ff", "#1a4971"),
    "listening": ("#d7f5d7", "#1e5e1e"),
    "paused": ("#fff3cd", "#7a5b00"),
    "stopped": ("#e0e0e0", "#333333"),
    "error": ("#f8d7da", "#7a1a22"),
}


class MainWindow(QMainWindow):
    partial_received = Signal(str)
    final_received = Signal(str)
    status_received = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Signify -- Speech to ASL")
        self.resize(1100, 600)

        self._session: Optional[SignifySession] = None
        self._finalized_lines: list[str] = []
        self._current_partial = ""

        self._build_ui()

        self.partial_received.connect(self._on_partial)
        self.final_received.connect(self._on_final)
        self.status_received.connect(self._on_status)

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)

        control_row = QHBoxLayout()
        self.start_stop_btn = QPushButton("Start")
        self.start_stop_btn.clicked.connect(self._on_start_stop_clicked)
        self.pause_resume_btn = QPushButton("Pause")
        self.pause_resume_btn.setEnabled(False)
        self.pause_resume_btn.clicked.connect(self._on_pause_resume_clicked)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        control_row.addWidget(self.start_stop_btn)
        control_row.addWidget(self.pause_resume_btn)
        control_row.addWidget(self.clear_btn)
        layout.addLayout(control_row)

        # Off by default. Locked while a session runs, so the setting cannot change mid-recording.
        record_row = QHBoxLayout()
        self.record_chk = QCheckBox("Save microphone audio to a WAV file (off)")
        self.record_chk.setChecked(False)
        self.record_chk.toggled.connect(
            lambda on: self.record_chk.setText(
                "Save microphone audio to a WAV file (on)" if on else "Save microphone audio to a WAV file (off)"
            )
        )
        self.rec_label = QLabel()
        self.rec_label.setStyleSheet("color: #7a1a22; font-weight: bold;")
        self.rec_label.hide()
        record_row.addWidget(self.record_chk)
        record_row.addStretch(1)
        record_row.addWidget(self.rec_label)
        layout.addLayout(record_row)

        self.transcript_view = QTextEdit()
        self.transcript_view.setReadOnly(True)
        layout.addWidget(self.transcript_view, stretch=1)

        self.status_label = QLabel()
        self.status_label.setAlignment(Qt.AlignCenter)
        self._set_status_style("idle", "Idle")
        layout.addWidget(self.status_label)

        export_row = QHBoxLayout()
        self.export_btn = QPushButton("Export...")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._on_export_clicked)
        export_row.addWidget(self.export_btn)
        layout.addLayout(export_row)

        self.sign_panel = SignPanel()
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(central)
        splitter.addWidget(self.sign_panel)
        splitter.setSizes([380, 720])
        self.setCentralWidget(splitter)

    def _set_status_style(self, state: str, text: str) -> None:
        bg, fg = _STATUS_STYLES.get(state, _STATUS_STYLES["idle"])
        self.status_label.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 6px; border-radius: 4px;"
        )
        self.status_label.setText(text)

    def _refresh_transcript_display(self) -> None:
        parts = [f"<div>{html.escape(line)}</div>" for line in self._finalized_lines]
        if self._current_partial:
            parts.append(
                f"<div style='color: gray; font-style: italic;'>{html.escape(self._current_partial)}</div>"
            )
        self.transcript_view.setHtml("".join(parts))
        scrollbar = self.transcript_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    @Slot(str)
    def _on_partial(self, text: str) -> None:
        self._current_partial = text
        self._refresh_transcript_display()

    @Slot(str)
    def _on_final(self, text: str) -> None:
        self._finalized_lines.append(text)
        self._current_partial = ""
        self._refresh_transcript_display()
        self.sign_panel.sign(text)

    @Slot(str, str)
    def _on_status(self, state: str, detail: str) -> None:
        label = state.capitalize()
        if detail:
            label += f": {detail}"
        self._set_status_style(state, label)
        self._update_recording_widgets(state)

        if state == "loading":
            self.start_stop_btn.setEnabled(False)
        elif state == "listening":
            self.start_stop_btn.setEnabled(True)
            self.start_stop_btn.setText("Stop")
            self.pause_resume_btn.setEnabled(True)
            self.pause_resume_btn.setText("Pause")
            self.export_btn.setEnabled(True)
        elif state == "paused":
            self.pause_resume_btn.setText("Resume")
        elif state == "stopped":
            self.start_stop_btn.setEnabled(True)
            self.start_stop_btn.setText("Start")
            self.pause_resume_btn.setEnabled(False)
        elif state == "error":
            self.start_stop_btn.setEnabled(True)
            self.start_stop_btn.setText("Start")
            self.pause_resume_btn.setEnabled(False)

    def _on_start_stop_clicked(self) -> None:
        if self.start_stop_btn.text() == "Start":
            self._start_session()
        else:
            self._stop_session()

    def _start_session(self) -> None:
        self._session = SignifySession(
            engine=VoskAdapter(), vad=SileroVAD(), record_audio=self.record_chk.isChecked()
        )
        self._session.on_partial(lambda r: self.partial_received.emit(r.text))
        self._session.on_final(lambda r: self.final_received.emit(r.text))
        self._session.on_status(lambda e: self.status_received.emit(e.state, e.detail or ""))

        self.start_stop_btn.setEnabled(False)
        self.record_chk.setEnabled(False)
        threading.Thread(target=self._session.start, daemon=True).start()

    def _update_recording_widgets(self, state: str) -> None:
        recording = self._session is not None and self._session.is_recording
        self.rec_label.setVisible(recording)
        if recording:
            self.rec_label.setText(f"REC  Saving microphone audio to {self._session.wav_path}")
        if state in ("stopped", "error"):
            self.record_chk.setEnabled(True)

    def _stop_session(self) -> None:
        if self._session is None:
            return
        self.start_stop_btn.setEnabled(False)
        threading.Thread(target=self._session.stop, daemon=True).start()

    def _on_pause_resume_clicked(self) -> None:
        if self._session is None:
            return
        if self.pause_resume_btn.text() == "Pause":
            self._session.pause()
        else:
            self._session.resume()

    def _on_clear_clicked(self) -> None:
        if self._session is not None:
            self._session.clear()
        self._finalized_lines = []
        self._current_partial = ""
        self._refresh_transcript_display()

    def _on_export_clicked(self) -> None:
        if self._session is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "Export to folder")
        if not directory:
            return
        try:
            self._session.export(directory)
        except OSError as exc:
            self._set_status_style("error", f"Error: export failed: {exc}")
            return
        self._set_status_style("stopped", f"Exported to {directory}")

    def closeEvent(self, event) -> None:
        if self._session is not None:
            try:
                self._session.stop()
            except Exception:
                pass
        event.accept()
