# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtWidgets

from city_synth_lidar.core.scene import ExportParams
from city_synth_lidar.sensors.presets import SensorPreset, get_preset, list_presets
from city_synth_lidar.ui.widgets import (
    Disclosure,
    create_int_spin,
    create_spin,
    form_layout,
    format_count,
    format_number,
    label,
    panel_layout,
    scroll_area,
)


LOCKED_TOOLTIP = "Seçili sensör belirler."


class LidarPanel(QtWidgets.QWidget):
    """
    LiDAR export controls with sensor presets.

    Design goals:
    - User selects a sensor preset instead of tuning low-level physical parameters manually.
    - Preset-determined parameters are locked (disabled) and annotated with tooltips.
    - Point density is derived from pulse rate + flight parameters (not a direct user input).
    """

    exportRequested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._active_preset: Optional[SensorPreset] = None
        self._labels: dict[str, QtWidgets.QLabel] = {}

        content = QtWidgets.QWidget()
        layout = panel_layout(content)

        # --- Sensor ---
        layout.addWidget(label("Sensör", "sectionTitle"))
        self.sensor_preset = QtWidgets.QComboBox()
        self.sensor_preset.setAccessibleName("LiDAR sensörü")
        for preset in list_presets():
            self.sensor_preset.addItem(preset.display_name, preset.name)
        layout.addWidget(self.sensor_preset)
        self.sensor_info = label("", "muted")
        layout.addWidget(self.sensor_info)

        # --- Numeric parameters ---
        self.params: dict[str, QtWidgets.QWidget] = {
            "altitude_m": create_spin(5, 5000, 80, 5, decimals=1, suffix=" m"),
            "fov_deg": create_spin(1, 179, 70, 1, decimals=1, suffix="°"),
            "platform_speed_mps": create_spin(0.1, 250, 5.0, 0.5, decimals=1, suffix=" m/s"),
            "seed": create_int_spin(0, 10_000, 42),
            "dropout_rate": create_spin(0, 1, 0.02, 0.01),
            "beam_divergence_mrad": create_spin(0.01, 10, 0.1, 0.01, suffix=" mrad"),
            "noise_range_sigma": create_spin(0, 0.1, 0.02, 0.005, suffix=" m"),
            "noise_xy_sigma": create_spin(0, 0.5, 0.05, 0.01, suffix=" m"),
            "position_error_tau_s": create_spin(0.1, 3600, 60, 5, decimals=1, suffix=" s"),
            "max_returns": create_int_spin(1, 15, 1),
            "min_return_energy": create_spin(0, 1, 0.01, 0.01),
        }

        # --- Flight ---
        layout.addSpacing(8)
        layout.addWidget(label("Uçuş", "sectionTitle"))
        self.flight_mode = QtWidgets.QComboBox()
        for text, value in (
            ("Izgara uçuş hatları", "grid_flightlines"),
            ("Tek hat", "single_line"),
            ("CSV yörüngesi", "trajectory_csv"),
        ):
            self.flight_mode.addItem(text, value)
        self.trajectory_csv_path = QtWidgets.QLineEdit()
        self.trajectory_csv_path.setPlaceholderText("X, Y, Z sütunlu CSV")
        self.trajectory_csv_path.setToolTip("İsteğe bağlı sütunlar: Timestamp, Roll, Pitch, Yaw (radyan). Yaw yoksa hareket yönü kullanılır.")
        self.btn_browse_traj = QtWidgets.QPushButton("Gözat…")
        self.btn_browse_traj.clicked.connect(self._browse_trajectory_csv)
        self._traj_row = QtWidgets.QWidget()
        traj_layout = QtWidgets.QHBoxLayout(self._traj_row)
        traj_layout.setContentsMargins(0, 0, 0, 0)
        traj_layout.addWidget(self.trajectory_csv_path, 1)
        traj_layout.addWidget(self.btn_browse_traj)

        form = self._flight_form = form_layout()
        form.addRow(self._mk_label("Uçuş modu", "flight_mode"), self.flight_mode)
        form.addRow(self._mk_label("Yörünge", "trajectory_csv_path"), self._traj_row)
        form.addRow(self._mk_label("İrtifa", "altitude_m"), self.params["altitude_m"])
        form.addRow(self._mk_label("Platform hızı", "platform_speed_mps"), self.params["platform_speed_mps"])
        form.addRow(self._mk_label("Tarama açısı (FOV)", "fov_deg"), self.params["fov_deg"])
        self.params["altitude_m"].setToolTip("Sahnenin en yüksek noktasının üstündeki yükseklik")
        layout.addLayout(form)

        # --- Derived density ---
        card = QtWidgets.QFrame()
        card.setObjectName("card")
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(12, 8, 12, 10)
        card_layout.setSpacing(2)
        card_layout.addWidget(label("Beklenen yoğunluk", "muted"))
        self.density_value = label("", "figure")
        card_layout.addWidget(self.density_value)
        self.density_note = label("", "muted")
        card_layout.addWidget(self.density_note)
        layout.addWidget(card)

        # --- Outputs ---
        layout.addSpacing(8)
        layout.addWidget(label("LAS yanında üretilecekler", "sectionTitle"))
        self.export_ground_truth = QtWidgets.QCheckBox("Nokta etiketleri (ground truth)")
        self.export_trajectory = QtWidgets.QCheckBox("Sensör yörüngesi (.csv)")
        self.export_bboxes = QtWidgets.QCheckBox("Nesne sınır kutuları")
        for box in (self.export_ground_truth, self.export_trajectory, self.export_bboxes):
            box.setChecked(True)
            layout.addWidget(box)

        # --- Advanced ---
        self.sensor_model = QtWidgets.QComboBox()
        self.sensor_model.addItems(["airborne_fan", "velodyne_vlp16", "ouster_os1_64"])
        self.use_cuda = QtWidgets.QCheckBox("Son işlemede CUDA kullan (CuPy)")
        self.use_cuda.setToolTip("Gürültü ve yoğunluk (intensity) adımlarını GPU'da çalıştırır; ışın izleme CPU'da kalır.")
        advanced = form_layout()
        for text, key, widget in (
            ("Menzil gürültüsü (σ)", "noise_range_sigma", self.params["noise_range_sigma"]),
            ("Konum hatası (σ)", "noise_xy_sigma", self.params["noise_xy_sigma"]),
            ("Hata korelasyon süresi", "position_error_tau_s", self.params["position_error_tau_s"]),
            ("Kayıp oranı (0–1)", "dropout_rate", self.params["dropout_rate"]),
            ("Rastgelelik tohumu", "seed", self.params["seed"]),
            ("Tarama tipi", "scan_type", self.sensor_model),
            ("Işın sapması", "beam_divergence_mrad", self.params["beam_divergence_mrad"]),
            ("En fazla dönüş", "max_returns", self.params["max_returns"]),
            ("En düşük dönüş enerjisi", "min_return_energy", self.params["min_return_energy"]),
        ):
            advanced.addRow(self._mk_label(text, key), widget)
        self.params["noise_xy_sigma"].setToolTip("GNSS/IMU kaynaklı yatay hata; uçuş hattını birlikte kaydırır")
        self.params["position_error_tau_s"].setToolTip("Konum hatasının ne kadar sürede değiştiği; küçük değer hızlı değişim demektir")
        advanced.addRow(self.use_cuda)
        layout.addSpacing(8)
        layout.addWidget(Disclosure("Gelişmiş ayarlar", advanced))
        layout.addStretch()

        # The run button stays visible while the settings scroll.
        self.btn_export = QtWidgets.QPushButton("Simülasyonu Başlat")
        self.btn_export.setObjectName("run")
        self.btn_export.setToolTip("Taramayı başlat (F5)")
        self.btn_export.clicked.connect(self.exportRequested.emit)
        footer = QtWidgets.QWidget()
        footer_layout = panel_layout(footer)
        footer_layout.addWidget(self.btn_export)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(scroll_area(content), 1)
        outer.addWidget(footer)

        # Kept only so that scene files round-trip; the simulator does not use it.
        self._tile_size_m = ExportParams().tile_size_m
        self._area_m2 = 0.0

        # --- Wiring ---
        self.flight_mode.currentIndexChanged.connect(lambda _: self._sync_trajectory_controls())
        self.flight_mode.currentIndexChanged.connect(lambda _: self._refresh_derived_fields())
        for key in ("altitude_m", "fov_deg", "platform_speed_mps"):
            widget = self.params[key]
            if isinstance(widget, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
                widget.valueChanged.connect(lambda *_: self._refresh_derived_fields())
        self.sensor_preset.currentIndexChanged.connect(self._on_preset_changed)

        # Initial state
        self._sync_trajectory_controls()
        self._on_preset_changed()

    def _mk_label(self, text: str, key: str) -> QtWidgets.QLabel:
        widget = QtWidgets.QLabel(text)
        self._labels[key] = widget
        return widget

    def _browse_trajectory_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Yörünge CSV'si seç", "", "CSV (*.csv)")
        if path:
            self.trajectory_csv_path.setText(path)

    def _sync_trajectory_controls(self) -> None:
        self._flight_form.setRowVisible(self._traj_row, self.flight_mode.currentData() == "trajectory_csv")

    def set_area(self, area_m2: float) -> None:
        """Area that will be scanned, for the point count estimate."""
        self._area_m2 = max(float(area_m2), 0.0)
        self._refresh_derived_fields()

    def _on_preset_changed(self) -> None:
        preset_name = str(self.sensor_preset.currentData() or "").strip()
        self._active_preset = get_preset(preset_name)
        if self._active_preset is None:
            return
        self._apply_preset(self._active_preset, set_open_defaults=True)
        self._refresh_derived_fields()

    def _apply_preset(self, preset: SensorPreset, *, set_open_defaults: bool) -> None:
        # Apply locked parameters
        self._set_combo_value(self.sensor_model, preset.scan_type)
        self._set_spin_value("beam_divergence_mrad", preset.beam_divergence_mrad)
        self._set_spin_value("max_returns", int(preset.max_returns))

        # Apply default (but user-editable) parameters when user selects a sensor.
        if set_open_defaults:
            self._set_spin_value("fov_deg", preset.fov_deg)
            self._set_spin_value("altitude_m", preset.default_altitude_m)
            self._set_spin_value("platform_speed_mps", preset.default_speed_mps)
            self._set_spin_value("noise_range_sigma", preset.range_noise_m)
            self._set_spin_value("noise_xy_sigma", preset.xy_noise_m)

        # Lock rows defined by the preset (at minimum: scan_type, beam_divergence_mrad, max_returns).
        locked = set(preset.lock_params)
        for key in ("scan_type", "beam_divergence_mrad", "max_returns"):
            self._set_locked(key, key in locked)

        # Noise bounds: range noise is globally capped, UAV XY noise is capped tighter.
        self._apply_noise_bounds(preset)

        # Sensor info text (recommended + current derived density).
        self.sensor_info.setToolTip("\n".join(preset.sources) if preset.sources else "")
        if preset.notes:
            self.sensor_info.setToolTip((self.sensor_info.toolTip() + "\n" + preset.notes).strip())

    def _apply_noise_bounds(self, preset: SensorPreset) -> None:
        range_spin = self.params["noise_range_sigma"]
        xy_spin = self.params["noise_xy_sigma"]
        if isinstance(range_spin, QtWidgets.QDoubleSpinBox):
            range_spin.setRange(0.0, 0.1)
        if isinstance(xy_spin, QtWidgets.QDoubleSpinBox):
            if preset.category.upper().startswith("UAV"):
                xy_spin.setRange(0.0, 0.5)
            else:
                xy_spin.setRange(0.0, 5.0)

    def _set_locked(self, key: str, locked: bool) -> None:
        locked = bool(locked)
        text = self._labels.get(key)
        if text is not None:
            text.setToolTip(LOCKED_TOOLTIP if locked else "")
            text.setEnabled(not locked)

        widget: Optional[QtWidgets.QWidget]
        if key == "scan_type":
            widget = self.sensor_model
        else:
            widget = self.params.get(key)
        if widget is None:
            return
        widget.setEnabled(not locked)
        widget.setToolTip(LOCKED_TOOLTIP if locked else "")

    def _set_combo_value(self, combo: QtWidgets.QComboBox, value: str) -> None:
        idx = combo.findText(str(value))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _set_spin_value(self, key: str, value: float) -> None:
        widget = self.params.get(key)
        if widget is None:
            return
        if isinstance(widget, QtWidgets.QSpinBox):
            widget.setValue(int(value))
        elif isinstance(widget, QtWidgets.QDoubleSpinBox):
            widget.setValue(float(value))

    def _compute_density_from_ui(self) -> float:
        preset = self._active_preset
        if preset is None:
            return 0.0
        altitude = float(self.params["altitude_m"].value())  # type: ignore[union-attr]
        fov = float(self.params["fov_deg"].value())  # type: ignore[union-attr]
        speed = float(self.params["platform_speed_mps"].value())  # type: ignore[union-attr]
        return preset.estimate_density_pts_m2(altitude_m=altitude, speed_mps=speed, fov_deg=fov, flight_mode=self.flight_mode.currentData())

    def _refresh_derived_fields(self) -> None:
        density = self._compute_density_from_ui()
        preset = self._active_preset
        if preset is None:
            return
        self.sensor_info.setText(
            f"{preset.pulse_rate_hz / 1000:.0f} kHz darbe hızı, en fazla {preset.max_returns} dönüş, "
            f"{format_number(preset.beam_divergence_mrad, 2)} mrad ışın sapması. "
            f"Önerilen uçuş: {preset.default_altitude_m:.0f} m, {preset.default_speed_mps:.0f} m/s."
        )
        self.density_value.setText(f"{format_number(density, 0 if density >= 10 else 1)} nokta/m²")
        note = "Darbe hızı, irtifa, hız ve tarama açısından hesaplanır."
        if self._area_m2 > 0:
            note = f"Bu alanda yaklaşık {format_count(density * self._area_m2)} nokta (ilk dönüşler). " + note
        self.density_note.setText(note)

    def get_export_params(self) -> ExportParams:
        params: dict = {}
        for key, widget in self.params.items():
            if isinstance(widget, QtWidgets.QSpinBox):
                params[key] = int(widget.value())
            elif isinstance(widget, QtWidgets.QDoubleSpinBox):
                params[key] = float(widget.value())

        params["tile_size_m"] = self._tile_size_m
        params["flight_mode"] = self.flight_mode.currentData()
        params["sensor_model"] = self.sensor_model.currentText()
        params["sensor_preset"] = str(self.sensor_preset.currentData() or "")

        # The sensor's pulse rate drives the simulation; density is stored for reference.
        params["pulse_rate_hz"] = self._active_preset.pulse_rate_hz if self._active_preset else None
        params["density_pts_per_m2"] = float(self._compute_density_from_ui())

        traj = self.trajectory_csv_path.text().strip()
        params["trajectory_csv_path"] = traj or None
        params["use_cuda"] = bool(self.use_cuda.isChecked())
        params["export_ground_truth"] = bool(self.export_ground_truth.isChecked())
        params["export_trajectory"] = bool(self.export_trajectory.isChecked())
        params["export_bboxes"] = bool(self.export_bboxes.isChecked())
        return ExportParams(**params)

    def set_export_params(self, params: ExportParams) -> None:
        # Load numeric values then enforce locked preset values.
        self._tile_size_m = params.tile_size_m
        for key, widget in self.params.items():
            if not hasattr(params, key):
                continue
            value = getattr(params, key)
            if isinstance(widget, QtWidgets.QSpinBox):
                widget.setValue(int(value))
            elif isinstance(widget, QtWidgets.QDoubleSpinBox):
                widget.setValue(float(value))

        idx = self.flight_mode.findData(params.flight_mode)
        if idx >= 0:
            self.flight_mode.setCurrentIndex(idx)

        preset_name = str(getattr(params, "sensor_preset", "") or "")
        preset = get_preset(preset_name) or (list_presets()[0] if list_presets() else None)
        if preset is not None:
            self.sensor_preset.blockSignals(True)
            try:
                pidx = self.sensor_preset.findData(preset.name)
                if pidx >= 0:
                    self.sensor_preset.setCurrentIndex(pidx)
            finally:
                self.sensor_preset.blockSignals(False)
            self._active_preset = preset
            self._apply_preset(preset, set_open_defaults=False)

        idx = self.sensor_model.findText(getattr(params, "sensor_model", "airborne_fan"))
        if idx >= 0:
            self.sensor_model.setCurrentIndex(idx)

        self.trajectory_csv_path.setText(str(getattr(params, "trajectory_csv_path", "") or ""))
        self.use_cuda.setChecked(bool(getattr(params, "use_cuda", False)))
        self.export_ground_truth.setChecked(bool(getattr(params, "export_ground_truth", True)))
        self.export_trajectory.setChecked(bool(getattr(params, "export_trajectory", True)))
        self.export_bboxes.setChecked(bool(getattr(params, "export_bboxes", True)))
        self._sync_trajectory_controls()
        self._refresh_derived_fields()
