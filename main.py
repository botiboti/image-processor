"""
Image Processor
"""

import multiprocessing as mp
import sys
import time
from multiprocessing import Pool, Process, Queue
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ImageEditor:
    """Handles image processing."""

    @staticmethod
    def apply_hsv_adjustment(
        img: np.ndarray, hue: float, saturation: float, value: float
    ) -> np.ndarray:
        """Apply HSV adjustments."""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * value, 0, 255)
        hsv = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    @staticmethod
    def apply_blur_sharpen(img: np.ndarray, amount: float) -> np.ndarray:
        """Apply blur/sharpening."""
        if amount < 0:
            kernel_size = int(abs(amount) * 20) * 2 + 1
            kernel_size = max(3, min(kernel_size, 31))
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        elif amount > 0:
            # Use unsharp mask for proper sharpening without brightness change
            # Apply gaussian blur
            blurred = cv2.GaussianBlur(img, (0, 0), 3)
            # Blend original with blurred (unsharp mask)
            sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
            return sharpened
        return img.copy()

    @staticmethod
    def process_image(args) -> bool:
        """Process an image."""
        img_path, output_path, hue, sat, val, blur = args
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return False
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = ImageEditor.apply_hsv_adjustment(img, hue, sat, val)
            img = ImageEditor.apply_blur_sharpen(img, blur)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), img_bgr)
            return True
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return False

    @staticmethod
    def process_preview(
        image_data, hue, sat, val, blur, shm_name, shape, dtype, result_queue
    ):
        """Process preview in subprocess - uses pre-allocated shared memory from main process."""
        try:
            img = image_data

            # Apply effects
            img = ImageEditor.apply_hsv_adjustment(img, hue, sat, val)
            img = ImageEditor.apply_blur_sharpen(img, blur)

            # Attach to existing shared memory (created by main process)
            shm = SharedMemory(name=shm_name)
            shared_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            shared_array[:] = img[:]

            # Close our handle (main process still has reference)
            shm.close()

            # Signal success
            result_queue.put("done")
        except Exception as e:
            print(f"Preview error: {e}")
            result_queue.put(None)


class ProcessingThread(QThread):
    """Thread for processing images."""

    progress = Signal(int, str)
    finished = Signal(str)

    def __init__(self, image_files, output_folder, hue, sat, val, blur):
        super().__init__()
        self.image_files = image_files
        self.output_folder = output_folder
        self.hue = hue
        self.sat = sat
        self.val = val
        self.blur = blur

    def run(self):
        args_list = [
            (
                img_path,
                self.output_folder / img_path.name,
                self.hue,
                self.sat,
                self.val,
                self.blur,
            )
            for img_path in self.image_files
        ]

        total = len(args_list)
        with Pool(processes=mp.cpu_count()) as pool:
            for i, _ in enumerate(pool.imap(ImageEditor.process_image, args_list)):
                progress = int((i + 1) / total * 100)
                self.progress.emit(progress, f"Processing image {i + 1} of {total}")

        self.finished.emit(f"Complete! Processed {total} images")


class ImageEditorGUI(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Processor")
        self.setGeometry(100, 100, 1200, 800)

        # State
        self.source_folder: Optional[Path] = None
        self.output_folder: Optional[Path] = None
        self.image_files: List[Path] = []
        self.current_index: int = 0
        self.current_image: Optional[np.ndarray] = None
        self.show_preview: bool = True
        self.processing_thread: Optional[ProcessingThread] = None
        self.original_pixmap: Optional[QPixmap] = None

        # Subprocess-based preview processing
        self.preview_process: Optional[Process] = None
        self.preview_queue: Optional[Queue] = None
        self.preview_shm: Optional[SharedMemory] = None

        # Effect parameters
        self.hue: float = 0.0
        self.saturation: float = 1.0
        self.value: float = 1.0
        self.blur_sharpen: float = 0.0

        # Debounce timer for slider updates
        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self._process_preview)
        self.debounce_delay = 50  # ms

        # Timer to poll preview queue
        self.poll_timer = QTimer()
        self.poll_timer.timeout.connect(self._check_preview_queue)
        self.poll_timer.start(16)  # ~60 FPS polling

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Source folder selection
        source_layout = QHBoxLayout()
        self.source_btn = QPushButton("Source Folder")
        self.source_btn.clicked.connect(self.select_source_folder)
        self.source_label = QLabel("No folder selected")
        source_layout.addWidget(self.source_btn)
        source_layout.addWidget(self.source_label)
        source_layout.addStretch()
        main_layout.addLayout(source_layout)

        # Main content area
        content_layout = QHBoxLayout()

        # Left: Image display
        left_layout = QVBoxLayout()

        # Navigation
        nav_layout = QHBoxLayout()
        self.prev_btn = QPushButton("Prev")
        self.prev_btn.clicked.connect(self.navigate_prev)
        self.image_counter = QLabel("No images")
        self.next_btn = QPushButton("Next")
        self.next_btn.clicked.connect(self.navigate_next)
        nav_layout.addWidget(self.prev_btn)
        nav_layout.addWidget(self.image_counter)
        nav_layout.addWidget(self.next_btn)
        left_layout.addLayout(nav_layout)

        # Image display with QGraphicsView
        self.graphics_scene = QGraphicsScene()
        self.graphics_view = QGraphicsView(self.graphics_scene)
        self.graphics_view.setMinimumSize(400, 300)
        self.graphics_view.setStyleSheet("border: 2px solid #ddd;")
        self.graphics_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.graphics_view.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.graphics_view.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.pixmap_item = None
        left_layout.addWidget(self.graphics_view, 1)  # Stretch factor 1

        # Display mode toggle
        self.mode_btn = QPushButton(
            "Display Mode: " + "Preview" if self.show_preview else "Original"
        )
        self.mode_btn.clicked.connect(self.toggle_preview)
        left_layout.addWidget(self.mode_btn)

        content_layout.addLayout(left_layout, 2)  # 2/3 proportion

        # Right: Controls
        right_layout = QVBoxLayout()
        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        right_widget.setMaximumWidth(400)
        right_widget.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )

        effects_label = QLabel("Image Effects")
        effects_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        right_layout.addWidget(effects_label)

        # Hue
        self.hue_label = QLabel("Hue: 0")
        right_layout.addWidget(self.hue_label)
        self.hue_slider = QSlider(Qt.Orientation.Horizontal)
        self.hue_slider.setMinimum(-180)
        self.hue_slider.setMaximum(180)
        self.hue_slider.setValue(0)
        self.hue_slider.valueChanged.connect(self.update_hue)
        right_layout.addWidget(self.hue_slider)

        # Saturation
        self.sat_label = QLabel("Saturation: 1.00")
        right_layout.addWidget(self.sat_label)
        self.sat_slider = QSlider(Qt.Orientation.Horizontal)
        self.sat_slider.setMinimum(0)
        self.sat_slider.setMaximum(200)
        self.sat_slider.setValue(100)
        self.sat_slider.valueChanged.connect(self.update_saturation)
        right_layout.addWidget(self.sat_slider)

        # Value
        self.val_label = QLabel("Value: 1.00")
        right_layout.addWidget(self.val_label)
        self.val_slider = QSlider(Qt.Orientation.Horizontal)
        self.val_slider.setMinimum(0)
        self.val_slider.setMaximum(200)
        self.val_slider.setValue(100)
        self.val_slider.valueChanged.connect(self.update_value)
        right_layout.addWidget(self.val_slider)

        # Sharpness/Blur
        self.sharp_label = QLabel("Sharpness: 0.00")
        right_layout.addWidget(self.sharp_label)
        sharp_desc = QLabel("Blur ← → Sharpness")
        sharp_desc.setStyleSheet("font-size: 10px; color: #888;")
        right_layout.addWidget(sharp_desc)
        self.sharp_slider = QSlider(Qt.Orientation.Horizontal)
        self.sharp_slider.setMinimum(-100)
        self.sharp_slider.setMaximum(100)
        self.sharp_slider.setValue(0)
        self.sharp_slider.valueChanged.connect(self.update_sharpness)
        right_layout.addWidget(self.sharp_slider)

        right_layout.addStretch()
        content_layout.addWidget(right_widget, 1)  # 1/3 proportion

        main_layout.addLayout(content_layout, 1)  # Give content area stretch priority

        # Output folder selection
        output_layout = QHBoxLayout()
        self.output_btn = QPushButton("Output Folder")
        self.output_btn.clicked.connect(self.select_output_folder)
        self.output_label = QLabel("No folder selected")
        output_layout.addWidget(self.output_btn)
        output_layout.addWidget(self.output_label)
        output_layout.addStretch()
        main_layout.addLayout(output_layout)

        # Apply button
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(self.apply_effects)
        self.apply_btn.setEnabled(False)
        main_layout.addWidget(self.apply_btn)

        # Progress bar
        self.progress_text = QLabel("")
        main_layout.addWidget(self.progress_text)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

    def select_source_folder(self):
        """Select source folder."""
        folder = QFileDialog.getExistingDirectory(self, "Select Source Folder")
        if folder:
            self.source_folder = Path(folder)
            extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
            self.image_files = sorted(
                [
                    f
                    for f in self.source_folder.iterdir()
                    if f.is_file() and f.suffix.lower() in extensions
                ]
            )
            self.source_label.setText(
                f"{self.source_folder.name} ({len(self.image_files)} images)"
            )
            if self.image_files:
                self.current_index = 0
                self.load_current_image()
            self.update_apply_button()

    def select_output_folder(self):
        """Select output folder."""
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_folder = Path(folder)
            self.output_label.setText(self.output_folder.name)
            self.update_apply_button()

    def load_current_image(self):
        """Load and display current image."""
        if not self.image_files or self.current_index >= len(self.image_files):
            return

        img_path = self.image_files[self.current_index]
        img = cv2.imread(str(img_path))
        if img is not None:
            self.current_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Create original pixmap for non-preview mode
            h, w, ch = self.current_image.shape
            bytes_per_line = ch * w
            qimage = QImage(
                self.current_image.data,
                w,
                h,
                bytes_per_line,
                QImage.Format.Format_RGB888,
            )
            self.original_pixmap = QPixmap.fromImage(qimage)

            self.update_display()
            self.image_counter.setText(
                f"Image {self.current_index + 1} of {len(self.image_files)}"
            )

    def update_display(self):
        """Update the image display (called when loading new image or toggling preview)."""
        if self.current_image is None:
            return

        if self.show_preview:
            self._process_preview()
        else:
            # Show original image
            self._set_pixmap(self.original_pixmap)

    def _process_preview(self):
        """Process the preview image in a subprocess."""
        if self.current_image is None or not self.show_preview:
            return

        # Terminate old subprocess (non-blocking)
        if self.preview_process is not None and self.preview_process.is_alive():
            self.preview_process.terminate()

        # Clean up old shared memory if it exists
        if self.preview_shm is not None:
            try:
                self.preview_shm.close()
                self.preview_shm.unlink()
            except:
                pass
            self.preview_shm = None

        # Create shared memory for the result (main process creates and manages it)
        shape = self.current_image.shape
        dtype = self.current_image.dtype
        size = self.current_image.nbytes
        self.preview_shm = SharedMemory(create=True, size=size)

        # Create new queue and process
        self.preview_queue = Queue()

        self.preview_process = Process(
            target=ImageEditor.process_preview,
            args=(
                self.current_image,
                self.hue,
                self.saturation,
                self.value,
                self.blur_sharpen,
                self.preview_shm.name,
                shape,
                dtype,
                self.preview_queue,
            ),
        )
        self.preview_process.start()

    def _set_pixmap(self, pixmap):
        """Set pixmap in graphics view with aspect ratio preservation."""

        # Defer all scene operations to avoid blocking slider
        def update_scene():
            # Clear existing items
            self.graphics_scene.clear()

            # Add new pixmap item
            self.pixmap_item = QGraphicsPixmapItem(pixmap)
            self.graphics_scene.addItem(self.pixmap_item)

            # Fit the view to the scene
            self.graphics_scene.setSceneRect(self.pixmap_item.boundingRect())
            self.graphics_view.fitInView(
                self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
            )

        QTimer.singleShot(0, update_scene)

    def _check_preview_queue(self):
        """Poll the preview queue for results (non-blocking)."""
        if self.preview_queue is None or self.preview_shm is None:
            return

        try:
            # Non-blocking check
            if not self.preview_queue.empty():
                t0 = time.perf_counter()
                result = self.preview_queue.get_nowait()
                t1 = time.perf_counter()
                print(f"[TIMING] Queue get_nowait: {(t1 - t0) * 1000:.2f}ms")

                if result == "done":
                    # Subprocess has written to our shared memory
                    # Read from the shared memory we created
                    shape = self.current_image.shape
                    dtype = self.current_image.dtype
                    img = np.ndarray(shape, dtype=dtype, buffer=self.preview_shm.buf)
                    t2 = time.perf_counter()
                    print(f"[TIMING] Access shared memory: {(t2 - t1) * 1000:.2f}ms")

                    # Convert to QPixmap (need to force a copy before cleanup)
                    h, w, ch = shape
                    bytes_per_line = ch * w
                    qimage = QImage(
                        img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
                    )
                    # Force QImage to copy the data by creating a copy
                    qimage = qimage.copy()
                    t3 = time.perf_counter()
                    print(f"[TIMING] Create QImage + copy: {(t3 - t2) * 1000:.2f}ms")

                    pixmap = QPixmap.fromImage(qimage)
                    t4 = time.perf_counter()
                    print(f"[TIMING] Create QPixmap: {(t4 - t3) * 1000:.2f}ms")

                    # Display
                    self._set_pixmap(pixmap)
                    t5 = time.perf_counter()
                    print(f"[TIMING] _set_pixmap call: {(t5 - t4) * 1000:.2f}ms")
                    print(f"[TIMING] TOTAL UI thread work: {(t5 - t0) * 1000:.2f}ms\n")

                    # Clean up shared memory from main process (close and unlink)
                    try:
                        self.preview_shm.close()
                        self.preview_shm.unlink()
                    except:
                        pass
                    self.preview_shm = None
                    t6 = time.perf_counter()
                    print(f"[TIMING] Cleanup shared memory: {(t6 - t5) * 1000:.2f}ms")

                # Clear queue reference after processing
                self.preview_queue = None
        except Exception as e:
            # Log the exception to debug
            print(f"[ERROR] Exception in _check_preview_queue: {e}")
            import traceback

            traceback.print_exc()

    def navigate_prev(self):
        """Navigate to previous image."""
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()

    def navigate_next(self):
        """Navigate to next image."""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.load_current_image()

    def toggle_preview(self):
        """Toggle between preview and original."""
        self.show_preview = not self.show_preview
        mode_text = "Preview" if self.show_preview else "Original"
        self.mode_btn.setText(f"Display Mode: {mode_text}")
        self.update_display()

    def update_hue(self, value):
        """Update hue parameter."""
        self.hue = float(value)
        self.hue_label.setText(f"Hue: {value}")
        self._schedule_update()

    def update_saturation(self, value):
        """Update saturation parameter."""
        self.saturation = value / 100.0
        self.sat_label.setText(f"Saturation: {self.saturation:.2f}")
        self._schedule_update()

    def update_value(self, value):
        """Update value parameter."""
        self.value = value / 100.0
        self.val_label.setText(f"Value: {self.value:.2f}")
        self._schedule_update()

    def update_sharpness(self, value):
        """Update sharpness parameter."""
        self.blur_sharpen = value / 100.0
        label_text = "Blur" if self.blur_sharpen < 0 else "Sharpness"
        self.sharp_label.setText(f"{label_text}: {abs(self.blur_sharpen):.2f}")
        self._schedule_update()

    def _schedule_update(self):
        """Schedule a debounced display update."""
        self.update_timer.start(self.debounce_delay)

    def update_apply_button(self):
        """Enable/disable apply button."""
        self.apply_btn.setEnabled(bool(self.image_files) and bool(self.output_folder))

    def apply_effects(self):
        """Apply effects to all images."""
        if not self.image_files or not self.output_folder:
            return

        self.output_folder.mkdir(parents=True, exist_ok=True)

        self.apply_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        self.processing_thread = ProcessingThread(
            self.image_files,
            self.output_folder,
            self.hue,
            self.saturation,
            self.value,
            self.blur_sharpen,
        )
        self.processing_thread.progress.connect(self.on_progress)
        self.processing_thread.finished.connect(self.on_finished)
        self.processing_thread.start()

    def on_progress(self, value, text):
        """Handle progress updates."""
        self.progress_bar.setValue(value)
        self.progress_text.setText(text)

    def on_finished(self, message):
        """Handle processing completion."""
        self.progress_text.setText(message)
        self.apply_btn.setEnabled(True)

    def resizeEvent(self, event):
        """Handle window resize events."""
        super().resizeEvent(event)
        # Refit the view to maintain aspect ratio on resize
        if self.pixmap_item is not None:
            self.graphics_view.fitInView(
                self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
            )

    def closeEvent(self, event):
        """Handle window close event."""
        # Clean up any shared memory in the queue
        if self.preview_queue is not None:
            try:
                while not self.preview_queue.empty():
                    result = self.preview_queue.get_nowait()
                    if result is not None and isinstance(result, dict):
                        # Clean up any unprocessed shared memory
                        try:
                            shm = SharedMemory(name=result["shm_name"])
                            shm.close()
                            shm.unlink()
                        except:
                            pass
            except:
                pass

        # Terminate preview process
        if self.preview_process is not None and self.preview_process.is_alive():
            self.preview_process.terminate()
            self.preview_process.join(timeout=0.5)

        # Wait for processing thread
        if self.processing_thread is not None and self.processing_thread.isRunning():
            self.processing_thread.wait()

        super().closeEvent(event)


def main():
    app = QApplication([])
    window = ImageEditorGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
