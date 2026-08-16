from typing import Dict, List, Optional
import re
import inspect

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR

from utils.paddleocr_config import paddleocr_kwargs
from utils.plate_postprocess import (
    PLATE_COLOR_BGR,
    PaddlePlateRecognizer,
    PlateReading,
    PlateRegistry,
    read_plate,
    vote_readings,
)
from tracking.deep_sort import DeepSort
from tracking.sort import Sort
from utils.utils import (
    BGR_COLORS,
    VEHICLES,
    Vehicle,
    check_image_size,
    check_legit_plate,
    compute_color,
    crop_expanded_plate,
    draw_text,
    gettime,
    map_label,
)


class TrafficAnalysisService:
    """
    AI Traffic Analysis Service - Core processing pipeline.
    
    Analyzes traffic scenes with vehicle detection, license plate recognition,
    and multi-object tracking capabilities.

    - Detects vehicles and plates with YOLO
    - Tracks with SORT/DeepSORT
    - OCR with PaddleOCR
    - Exposes `process_frame` and `process_image`
    """

    def __init__(self, opts):
        self.opts = opts

        requested_device = getattr(self.opts, "device", "auto")
        self.opts.device = self._resolve_device(requested_device)
        self._is_cuda = str(self.opts.device).lower().startswith("cuda")

        # Detectors
        self.vehicle_detector = self._create_vehicle_detector(self.opts.vehicle_weight)
        self.plate_detector = YOLO(self.opts.plate_weight, task="detect")
        try:
            self.plate_detector.to(self.opts.device)
        except Exception:
            pass

        # OCR
        self.read_plate = bool(getattr(self.opts, "read_plate", True))
        ocr_kwargs = paddleocr_kwargs(lang=getattr(self.opts, "ocr_lang", "en"))
        try:
            if "use_gpu" in inspect.signature(PaddleOCR.__init__).parameters:
                ocr_kwargs["use_gpu"] = self._is_cuda
        except (ValueError, TypeError):
            pass
        self.ocr = PaddleOCR(**ocr_kwargs)
        self.ocr_thres: float = float(getattr(self.opts, "ocr_thres", 0.9))

        # The recogniser is injected rather than called directly, so it can be
        # replaced (a different PaddleOCR variant, a plate-specific model, a
        # YOLO character detector) without touching the pipeline below.
        # Crops are expanded before recognition; the recogniser needs the same
        # ratio to tell plate text from whatever the margin dragged in.
        self.plate_expand_ratio: float = float(getattr(self.opts, "plate_expand_ratio", 0.15))
        self.recognizer = PaddlePlateRecognizer(
            self.ocr, crop_expand_ratio=self.plate_expand_ratio
        )
        # Anything that does not parse as a Vietnamese plate is not drawn.
        # Stencilled numbers, adverts and signage do get detected as plates, and
        # labelling them with a trailing "?" just puts noise in front of an
        # operator who needs to glance at the screen and move on. The reads are
        # still reported through the API, where they are useful for diagnosing
        # what the pipeline is missing.
        self.draw_invalid_plates: bool = bool(getattr(self.opts, "draw_invalid_plates", False))

        # Plates are detected on the full frame instead of inside each vehicle
        # crop. Measured on data/assets, the crop-based path found 7 plates
        # across 10 images while full-frame at 1280 found 39 - and it keeps
        # working when the vehicle detector misses the vehicle entirely.
        self.plate_imgsz: int = int(getattr(self.opts, "plate_imgsz", 1280))
        # Plate boxes smaller than this are too small to recognise; skipping
        # them keeps OCR cost proportional to useful work.
        self.min_plate_px: int = int(getattr(self.opts, "min_plate_px", 16))
        # Cap OCR calls per frame so a frame full of false positives cannot
        # stall the stream.
        self.max_ocr_per_frame: int = int(getattr(self.opts, "max_ocr_per_frame", 8))
        # Stop re-reading a vehicle after this many attempts. Without it, a
        # plate that never quite reaches ocr_thres is re-recognised on every
        # frame for as long as the vehicle is visible - the single largest
        # source of wasted work measured on the sample footage.
        self.max_ocr_per_track: int = int(getattr(self.opts, "max_ocr_per_track", 5))
        # Detection/tracking rate. 0 means every frame. A 25 fps camera needs
        # 2.15x this machine to process every frame; at 8 fps the same work fits
        # in 84% of real time, still gives 8-32 reads per vehicle at gate speeds
        # (a vehicle is legible for 1-4 s), and loses no vehicles. Frames that
        # arrive in between are passed through with the last known overlay, so
        # the operator still sees full-rate video.
        self.detect_fps: float = float(getattr(self.opts, "detect_fps", 0.0))
        self._last_detect_at: float = 0.0
        self._last_overlays: List[tuple] = []
        # Plates no vehicle claims have no track to hang an attempt count on, so
        # max_ocr_per_track cannot reach them - and on crowded footage most
        # plates are orphans, which is why capping per track alone changed
        # nothing. They are remembered by position instead: quantised centre ->
        # (reading, attempts, frame last seen).
        # One vehicle, one identity: a plate seen moments ago is adopted by a
        # new track instead of being registered as a rival spelling.
        self.plate_registry = PlateRegistry(
            max_age_frames=int(getattr(self.opts, 'plate_memory_frames', 90))
        )
        self._orphan_memory: Dict[tuple, dict] = {}
        self._orphan_grid_px: int = int(getattr(self.opts, "orphan_grid_px", 32))
        # Drop tracks this many frames after they were last seen, otherwise the
        # vehicles dict grows without bound and the API keeps returning cars
        # that left the scene long ago.
        self.track_max_age: int = int(getattr(self.opts, "track_max_age", 60))
        self.frame_index: int = 0
        # Plates detected in the current frame that no tracked vehicle claims -
        # still shown, because a readable plate is useful even when the vehicle
        # detector missed the vehicle.
        self.orphan_plates: List[dict] = []

        # Tracking
        # sort | bytetrack | botsort | deepsort. ByteTrack recovers tracks that
        # SORT drops when a detection dips below the confidence bar.
        self.tracker_type: str = str(getattr(self.opts, "tracker_type", "bytetrack")).lower()
        self.deepsort: bool = bool(getattr(self.opts, "deepsort", False))
        if self.deepsort:
            self.tracker_type = "deepsort"
        self.dsort_weight: str = str(getattr(self.opts, "dsort_weight", "weights/tracking/deepsort/ckpt.t7"))
        self.vehicles: Dict[int, Vehicle] = {}
        self._init_tracker()

        # Misc
        self.color = BGR_COLORS
        self.lang = getattr(self.opts, "lang", "en")

    def _create_vehicle_detector(self, weight_path: str) -> YOLO:
        detector = YOLO(weight_path, task="detect")
        try:
            detector.to(self.opts.device)
        except Exception:
            pass
        self.opts.vehicle_weight = weight_path
        return detector

    def _resolve_device(self, requested: Optional[str]) -> str:
        if requested is None:
            requested = "auto"
        requested = str(requested).strip().lower()
        if requested in {"auto", ""}:
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested.isdigit():
            return f"cuda:{requested}" if torch.cuda.is_available() else "cpu"
        if requested == "cuda":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested

    def _detect_and_track(self, frame: np.ndarray):
        """Detect vehicles and attach a track id to each.

        ByteTrack keeps a second association pass over the low-confidence
        detections that SORT throws away, which is exactly the case that breaks
        a track here: a vehicle briefly occluded or motion-blurred at the gate
        drops below the confidence bar for a frame or two, SORT loses it, and it
        comes back as a new id whose plate is then read from scratch. Measured
        on the sample clip: SORT produced 47 ids for ~11 vehicles, ByteTrack 31,
        while also holding more tracks per frame (4.4 vs 3.9).

        Returns ``(det_xyxy, det_cls, outputs)`` where `outputs` is Nx5 of
        ``[x1, y1, x2, y2, track_id]``.
        """
        if self.tracker_type in ("bytetrack", "botsort"):
            result = self.vehicle_detector.track(
                frame,
                verbose=False,
                imgsz=640,
                device=self.opts.device,
                conf=self.opts.vconf,
                persist=True,
                tracker=f"{self.tracker_type}.yaml",
            )[0]
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0, 5), dtype=int)
            det_xyxy = boxes.xyxy.cpu().numpy()
            det_cls = boxes.cls.cpu().numpy().astype(int)
            if boxes.id is None:
                return det_xyxy, det_cls, np.empty((0, 5), dtype=int)
            ids = boxes.id.cpu().numpy().astype(int).reshape(-1, 1)
            return det_xyxy, det_cls, np.hstack([det_xyxy.astype(int), ids])

        detection = self.vehicle_detector(
            frame, verbose=False, imgsz=640,
            device=self.opts.device, conf=self.opts.vconf,
        )[0]
        boxes = detection.boxes
        det_xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.empty((0, 4))
        det_cls = (boxes.cls.cpu().numpy().astype(int) if len(boxes)
                   else np.empty((0,), dtype=int))
        try:
            if self.deepsort:
                outputs = self.tracker.update(boxes.cpu().xywh, boxes.cpu().conf, frame)
            else:
                outputs = self.tracker.update(boxes.cpu().xyxy).astype(int)
        except Exception:
            outputs = np.empty((0, 5), dtype=int)
        return det_xyxy, det_cls, outputs

    def _init_tracker(self) -> None:
        if self.tracker_type in ("bytetrack", "botsort"):
            # Ultralytics owns the tracker state; clear it so ids restart.
            self.tracker = None
            try:
                self.vehicle_detector.predictor.trackers[0].reset()
            except Exception:
                try:
                    self.vehicle_detector.predictor = None
                except Exception:
                    pass
        elif self.deepsort:
            self.tracker = DeepSort(
                self.dsort_weight,
                max_dist=0.2,
                min_confidence=0.3,
                nms_max_overlap=0.5,
                max_iou_distance=0.7,
                max_age=70,
                n_init=3,
                nn_budget=100,
                use_cuda=self._is_cuda,
            )
        else:
            self.tracker = Sort()
        self.vehicles = {}
        self.frame_index = 0
        self.orphan_plates = []
        self._last_detect_at = 0.0
        self._last_overlays = []
        self._orphan_memory = {}
        if hasattr(self, "plate_registry"):
            self.plate_registry.clear()

    def reset(self) -> None:
        self._init_tracker()

    def set_vehicle_weight(self, weight_path: str) -> None:
        if not weight_path:
            raise ValueError("Vehicle weight path must be provided")
        self.vehicle_detector = self._create_vehicle_detector(weight_path)
        # reset tracker state so IDs restart for the new model
        self.reset()

    def _extract_plate_text(self, plate_image):
        """Backwards-compatible ``(text, confidence)`` wrapper.

        Kept so existing callers keep working; new code should use
        :meth:`read_plate_image`, which also returns validity and colour.
        """
        reading = self.read_plate_image(plate_image)
        return reading.text, reading.ocr_conf

    def read_plate_image(self, plate_image) -> PlateReading:
        """Recognise one plate crop and post-process it."""
        return read_plate(plate_image, self.recognizer)

    @staticmethod
    def _containment(inner, outer) -> float:
        """Fraction of `inner`'s area that lies inside `outer`."""
        x1 = max(inner[0], outer[0])
        y1 = max(inner[1], outer[1])
        x2 = min(inner[2], outer[2])
        y2 = min(inner[3], outer[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        overlap = float(x2 - x1) * float(y2 - y1)
        area = max(1.0, float(inner[2] - inner[0]) * float(inner[3] - inner[1]))
        return overlap / area

    def _detect_plates(self, frame: np.ndarray) -> List[tuple]:
        """Detect plates across the whole frame.

        Returns ``[(xyxy, det_conf), ...]`` sorted by confidence, with boxes
        too small to recognise already discarded.
        """
        try:
            det = self.plate_detector(
                frame,
                verbose=False,
                imgsz=self.plate_imgsz,
                device=self.opts.device,
                conf=self.opts.pconf,
            )[0]
        except Exception:
            return []

        if det.boxes is None or len(det.boxes) == 0:
            return []

        xyxy = det.boxes.xyxy.cpu().numpy().astype(int)
        confs = det.boxes.conf.cpu().numpy()

        plates = []
        for box, conf in zip(xyxy, confs):
            w, h = box[2] - box[0], box[3] - box[1]
            if w < self.min_plate_px or h < max(6, self.min_plate_px // 2):
                continue
            plates.append((box, float(conf)))
        plates.sort(key=lambda p: -p[1])
        return plates

    def _orphan_key(self, pbox) -> tuple:
        """Quantised centre of a plate box, used to recognise it again later."""
        g = max(1, self._orphan_grid_px)
        cx = (int(pbox[0]) + int(pbox[2])) // 2
        cy = (int(pbox[1]) + int(pbox[3])) // 2
        return (cx // g, cy // g)

    def _sync_plates_with_registry(self) -> None:
        """Re-point every tracked vehicle at the registry's current spelling.

        A track that has spent its recognition budget stops contributing reads,
        so it would keep displaying whatever the registry said at the time. If
        the registry later merges that plate into a better-supported spelling,
        the stale track is precisely the duplicate record the registry was
        supposed to remove.
        """
        for vehicle in self.vehicles.values():
            if not vehicle.plate_canonical:
                continue
            merged = self.plate_registry.lookup(vehicle.plate_canonical)
            if merged is None or merged.canonical == vehicle.plate_canonical:
                continue
            vehicle.plate_number = merged.text
            vehicle.plate_canonical = merged.canonical
            vehicle.plate_valid = merged.is_valid
            vehicle.ocr_conf = merged.ocr_conf
            vehicle.plate_score = merged.score

    def _prune_tracks(self) -> None:
        """Forget tracks that have not been seen for a while.

        Without this the dict grows for the lifetime of the process: every
        Vehicle holds two cropped images, and the API returns every vehicle
        ever tracked, including ones that left the scene long ago.
        """
        stale = [
            tid for tid, v in self.vehicles.items()
            if self.frame_index - v.last_seen_frame > self.track_max_age
        ]
        for tid in stale:
            del self.vehicles[tid]

        expired = [
            k for k, v in self._orphan_memory.items()
            if self.frame_index - v["frame"] > self.track_max_age
        ]
        for k in expired:
            del self._orphan_memory[k]

    def active_vehicles(self) -> Dict[int, Vehicle]:
        """Vehicles seen in the most recent frame."""
        return {
            tid: v for tid, v in self.vehicles.items()
            if v.last_seen_frame == self.frame_index
        }

    def _draw_plate(self, canvas, pbox, text: str, color_name: str, valid: bool) -> None:
        """Draw a plate box and its text using the plate's own background colour.

        Colour-coding is the point: at a gate a guard needs to tell a military
        red plate from a state-blue one from an ordinary white one at a glance,
        without reading the characters.

        Reads that do not parse as a Vietnamese plate are skipped entirely -
        no box, no label - unless ``draw_invalid_plates`` is set. They are
        still returned by the API for diagnosis.
        """
        if not valid and not self.draw_invalid_plates:
            return

        box_bgr = PLATE_COLOR_BGR.get(color_name, PLATE_COLOR_BGR["unknown"])
        x1, y1, x2, y2 = (int(v) for v in pbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_bgr, 2)

        if not text:
            return

        label = text if valid else f"{text}?"
        # White plates need dark text; the darker backgrounds need light text.
        text_bgr = self.color["black"] if color_name in ("white", "yellow", "unknown") \
            else self.color["white"]
        try:
            draw_text(
                img=canvas,
                text=label,
                pos=(x1, max(0, y1 - 24)),
                font_scale=0.6,
                font_thickness=2,
                text_color=text_bgr,
                text_color_bg=box_bgr,
            )
        except Exception:
            pass

    def _redraw_last(self, frame: np.ndarray) -> np.ndarray:
        """Draw the most recent results onto a frame we chose not to analyse.

        Detection runs at `detect_fps`, which is below the camera's frame rate.
        The frames in between are still shown, carrying the previous overlay -
        boxes are a fraction of a second stale, which is invisible at gate
        speeds and much better than dropping the frames.
        """
        canvas = frame.copy()
        for kind, payload in self._last_overlays:
            try:
                if kind == "vehicle":
                    box, label, color = payload
                    cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), color, 1)
                    draw_text(img=canvas, text=label, pos=(box[0], box[1]),
                              text_color=self.color["blue"], text_color_bg=self.color["green"])
                else:
                    pbox, text, color_name, valid = payload
                    self._draw_plate(canvas, pbox, text, color_name, valid)
            except Exception:
                continue
        return canvas

    def should_process(self, now: Optional[float] = None) -> bool:
        """Whether this frame is due for detection under the `detect_fps` budget."""
        if self.detect_fps <= 0:
            return True
        now = gettime() if now is None else now
        return (now - self._last_detect_at) >= (1.0 / self.detect_fps)

    def process_frame(self, frame: np.ndarray, force: bool = False) -> np.ndarray:
        """Analyse a frame.

        `force` bypasses the `detect_fps` budget. Request/response callers must
        set it: the rate limit exists to shed frames from a camera that pushes
        faster than we can process, but an API client submitting two images
        200 ms apart expects both to be analysed, not the second to silently
        return the first one's overlay.
        """
        if frame is None or frame.size == 0:
            return frame

        now = gettime()
        if not force and not self.should_process(now):
            return self._redraw_last(frame)
        self._last_detect_at = now

        displayed_frame = frame.copy()
        t0 = gettime()
        self.frame_index += 1
        self.orphan_plates = []
        self._last_overlays = []

        # Vehicle detection + tracking
        det_xyxy, det_cls, outputs = self._detect_and_track(frame)

        label_lookup = VEHICLES.get(self.lang, VEHICLES.get("en", []))

        def resolve_label(cls_idx: int) -> str:
            try:
                return map_label(cls_idx, label_lookup)
            except Exception:
                return str(cls_idx)

        def _iou(a, b):
            x1 = max(a[0], b[0])
            y1 = max(a[1], b[1])
            x2 = min(a[2], b[2])
            y2 = min(a[3], b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            if inter <= 0:
                return 0.0
            area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
            area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
            union = area_a + area_b - inter
            return float(inter) / float(union + 1e-6)

        in_frame_ids: List[int] = []
        det_label_for_track: Dict[int, str] = {}

        for i in range(len(outputs)):
            tid = int(outputs[i, -1])
            in_frame_ids.append(tid)
            if tid not in self.vehicles:
                self.vehicles[tid] = Vehicle(track_id=tid)
            v = self.vehicles[tid]
            v.bbox_xyxy = outputs[i, :4]
            v.last_seen_frame = self.frame_index

            x1, y1, x2, y2 = v.bbox_xyxy
            cv2.rectangle(
                displayed_frame, (int(x1), int(y1)), (int(x2), int(y2)), compute_color(tid), 1
            )
            self._last_overlays.append(
                ("vehicle", ([int(x1), int(y1), int(x2), int(y2)],
                             v.vehicle_type or f"ID {tid}", compute_color(tid)))
            )

            if det_xyxy.shape[0] > 0:
                tb = np.array([float(x1), float(y1), float(x2), float(y2)])
                best_iou, best_idx = 0.0, None
                for j in range(det_xyxy.shape[0]):
                    iou_val = _iou(tb, det_xyxy[j])
                    if iou_val > best_iou:
                        best_iou, best_idx = iou_val, j
                if best_idx is not None and best_iou > 0.1:
                    label_text = resolve_label(int(det_cls[best_idx]))
                    det_label_for_track[tid] = label_text
                    v.vehicle_type = label_text

        if det_xyxy.shape[0] > 0 and det_cls.size > 0:
            for idx in range(det_xyxy.shape[0]):
                box = det_xyxy[idx].astype(int)
                label_text = resolve_label(int(det_cls[idx]))
                try:
                    draw_text(
                        img=displayed_frame,
                        text=str(label_text),
                        pos=(int(box[0]), int(box[1])),
                        text_color=self.color["blue"],
                        text_color_bg=self.color["green"],
                    )
                except Exception:
                    continue

        for tid in in_frame_ids:
            if tid not in det_label_for_track:
                v = self.vehicles[tid]
                label_text = v.vehicle_type if v.vehicle_type else f"ID {tid}"
                x1, y1, x2, _ = v.bbox_xyxy.astype(int)
                try:
                    draw_text(
                        img=displayed_frame,
                        text=str(label_text),
                        pos=(int(x1), int(y1)),
                        text_color=self.color["blue"],
                        text_color_bg=self.color["green"],
                    )
                except Exception:
                    continue
        # Plate recognition.
        #
        # Plates are detected on the whole frame rather than inside each
        # vehicle crop. The crop-based approach could only ever find a plate on
        # a vehicle the detector had already found and that survived a size
        # gate; on data/assets that path produced 7 plates across 10 images
        # against 39 for this one, and it returned nothing at all for images
        # where the vehicle detector found no vehicles despite clearly legible
        # plates.
        if self.read_plate:
            plates = self._detect_plates(frame)
            budget = self.max_ocr_per_frame
            # A vehicle owns at most one plate per frame. Plates are visited in
            # descending detector confidence, so the first match wins and any
            # further plate inside the same box is reported separately instead
            # of overwriting it - otherwise a single box drawn around a row of
            # parked motorbikes silently swallows every plate but one.
            claimed: set = set()

            for pbox, pconf in plates:
                # Attribute the plate to whichever tracked vehicle contains it.
                owner: Optional[Vehicle] = None
                best_containment = 0.35  # must be mostly inside to count
                for tid in in_frame_ids:
                    if tid in claimed:
                        continue
                    v = self.vehicles[tid]
                    if v.bbox_xyxy is None:
                        continue
                    c = self._containment(pbox, v.bbox_xyxy.astype(int))
                    if c > best_containment:
                        owner, best_containment = v, c
                if owner is not None:
                    claimed.add(owner.track_id)

                try:
                    plate_crop = crop_expanded_plate(pbox, frame, self.plate_expand_ratio)
                except Exception:
                    continue
                if plate_crop is None or plate_crop.size == 0:
                    continue

                # Skip OCR for a vehicle that already has a trusted read, but
                # keep drawing it. Unlike the previous version this is not a
                # permanent lock: a better-scoring read still replaces it.
                settled = (
                    owner is not None
                    and owner.plate_valid
                    and owner.ocr_conf >= self.ocr_thres
                )
                # A vehicle whose plate never quite clears the threshold used to
                # be re-read on every single frame. Five attempts is enough to
                # vote on, and bounds the cost of a plate that simply cannot be
                # read from this angle.
                if owner is not None:
                    exhausted = owner.ocr_attempts >= self.max_ocr_per_track
                    memo_key = None
                    memo = None
                else:
                    memo_key = self._orphan_key(pbox)
                    memo = self._orphan_memory.get(memo_key)
                    if memo is not None and (
                        self.frame_index - memo["frame"] > self.track_max_age
                    ):
                        memo = None
                    exhausted = memo is not None and memo["attempts"] >= self.max_ocr_per_track

                if settled or exhausted or budget <= 0:
                    # Reuse what this position last produced rather than
                    # dropping it, so a stationary plate stays on screen.
                    reading = memo["reading"] if memo is not None else None
                    if memo is not None:
                        memo["frame"] = self.frame_index
                else:
                    reading = read_plate(plate_crop, self.recognizer)
                    budget -= 1
                    if owner is not None:
                        owner.ocr_attempts += 1
                    else:
                        prev = memo["attempts"] if memo is not None else 0
                        best = memo["reading"] if memo is not None else None
                        if best is not None and best.score > reading.score:
                            reading = best
                        self._orphan_memory[memo_key] = {
                            "reading": reading,
                            "attempts": prev + 1,
                            "frame": self.frame_index,
                        }

                if owner is not None:
                    owner.license_plate_bbox = np.asarray(pbox, dtype=int)
                    owner.plate_image = plate_crop
                    owner.license_plate_score = pconf
                    if reading is not None:
                        owner.plate_readings.append(reading)
                        # Vote across every read of this vehicle rather than
                        # letting the single highest-scoring frame decide: a
                        # character now has to be misread the same way in most
                        # frames to survive.
                        consensus = vote_readings(owner.plate_readings) or reading
                        # Then reconcile against plates seen moments ago, so a
                        # tracker id switch cannot spawn a rival spelling of a
                        # plate already on screen.
                        consensus = self.plate_registry.resolve(
                            consensus, self.frame_index, owner.track_id
                        )
                        owner.plate_number = consensus.text
                        owner.plate_canonical = consensus.canonical
                        owner.plate_valid = consensus.is_valid
                        owner.plate_color = consensus.color
                        owner.ocr_conf = consensus.ocr_conf
                        owner.plate_score = consensus.score
                    label, color_name, valid = (
                        owner.plate_number, owner.plate_color, owner.plate_valid
                    )
                elif reading is not None and reading.text:
                    reading = self.plate_registry.resolve(
                        reading, self.frame_index, None
                    )
                    # No vehicle claims this plate - still report it, since a
                    # readable plate is what the operator actually needs.
                    self.orphan_plates.append(
                        dict(bbox=[int(x) for x in pbox], det_conf=pconf,
                             text=reading.text, canonical=reading.canonical,
                             ocr_conf=reading.ocr_conf, is_valid=reading.is_valid,
                             color=reading.color)
                    )
                    label, color_name, valid = (
                        reading.text, reading.color, reading.is_valid
                    )
                else:
                    continue

                self._draw_plate(displayed_frame, pbox, label, color_name, valid)
                self._last_overlays.append(
                    ("plate", ([int(x) for x in pbox], label, color_name, valid))
                )

        self._sync_plates_with_registry()
        self._prune_tracks()

        # FPS overlay
        dt = gettime() - t0
        fps = int(round(1.0 / dt, 0)) if dt > 0 else 0
        draw_text(
            img=displayed_frame,
            text=f"FPS: {fps}",
            font_scale=1,
            font_thickness=2,
            text_color=self.color["blue"],
            text_color_bg=self.color["white"],
        )

        return displayed_frame

    def process_image(self, img: np.ndarray) -> np.ndarray:
        self.reset()
        return self.process_frame(img, force=True)
