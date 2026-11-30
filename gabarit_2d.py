"""Gabarit 2D TSV : masques d'objets / couloir, un seul CSV en sortie.

API : Gabarit2D().analyze(rails, objets), puis export_csv(resultats, chemin).
ObjectDetector est facultatif : les masques du programme commun sont acceptés.
Les contours sont conservés dans des cellules JSON du CSV, sans fichier annexe.
Recouvrement dans l'image uniquement ; aucune distance ni collision 3D déduite.
"""
from __future__ import annotations
import argparse
from collections.abc import Iterable, Mapping
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

def _integer(value: Any, name: str, minimum: int=0) -> int:
    import numpy as np
    import cv2
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer, not a boolean')
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite integer') from exc
    if not math.isfinite(number) or not number.is_integer() or number < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(number)

def _finite(value: Any, name: str) -> float:
    import numpy as np
    import cv2
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a coordinate, not a boolean')
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    return number

def _boolean(value: Any, name: str) -> bool:
    import numpy as np
    import cv2
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value in {'True', 'False', 'true', 'false'}:
        return value.casefold() == 'true'
    raise ValueError(f'{name} must be a boolean or CSV True/False')

def _field(row: Mapping[str, Any], primary: str, alias: str) -> Any:
    import numpy as np
    import cv2
    if primary in row:
        return row[primary]
    if alias in row:
        return row[alias]
    raise ValueError(f'Missing required rail field {primary}')

def _binary(mask: Any, name: str) -> np.ndarray:
    """Accept binary bool, 0/1 and OpenCV 0/255 rasters without thresholding."""
    import numpy as np
    import cv2
    values = np.asarray(mask)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f'{name} must be a nonempty two-dimensional raster')
    if values.dtype.kind not in 'buif':
        raise ValueError(f'{name} must be a numeric or boolean binary raster')
    if values.dtype.kind == 'f' and (not np.isfinite(values).all()):
        raise ValueError(f'{name} contains nonfinite values')
    if values.dtype != np.bool_:
        if not (np.isin(values, (0, 1)).all() or np.isin(values, (0, 255)).all()):
            raise ValueError(f'{name} is not binary; threshold model output explicitly')
    return np.ascontiguousarray(values != 0)

def corridor_from_rows(rows: Iterable[Mapping[str, Any]], width: int, height: int, max_vertical_gap_px: float | None=None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Rasterize only valid, observed display profiles; return mask/support/meta.

    Input fields are the existing CSV's ``left_display_px``,
    ``right_display_px``, ``y_px``, ``display_valid`` and ``segment_index``.
    The aliases left_display/right_display/y are also accepted. Rows must be
    ordered by increasing integer y, with each segment appearing once. Invalid
    rows require y and segment_index, but their display coordinates may be empty.

    support[y, :] is True only on an observed row or an interpolated row between
    two VALID adjacent samples of the SAME segment. Invalid rows split support;
    no interpolation or extrapolation crosses segment boundaries or large gaps.

    Default gap inference: take the median of the smaller half of consecutive
    within-segment sample spacings, allow twice that spacing, capped at 16 px.
    This conservative project default handles 6/8 px sampling and resists large
    gaps even for a two-row input. For intentionally coarser sampling, pass an
    explicit positive maximum. Every inferred choice and split is in metadata.
    """
    import numpy as np
    import cv2
    width = _integer(width, 'width', 1)
    height = _integer(height, 'height', 1)
    parsed: list[dict[str, Any]] = []
    last_y: int | None = None
    last_segment: int | None = None
    seen_segments: set[int] = set()
    spacings: list[int] = []
    for number, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f'Rail row {number} must be a mapping')
        y = _integer(_field(row, 'y_px', 'y'), f'row {number} y')
        if y >= height:
            raise ValueError(f'Rail row {number} y is outside the original image')
        sid = _integer(row.get('segment_index'), f'row {number} segment_index')
        valid = _boolean(row.get('display_valid'), f'row {number} display_valid')
        if last_y is not None and y <= last_y:
            raise ValueError('Rail rows must be strictly increasing in y; overlapping segments are ambiguous')
        if sid != last_segment:
            if sid in seen_segments:
                raise ValueError('A rail segment cannot reappear after another segment')
            seen_segments.add(sid)
        elif last_y is not None:
            spacings.append(y - last_y)
        item: dict[str, Any] = {'y': y, 'segment_index': sid, 'valid': valid}
        if valid:
            left = _finite(_field(row, 'left_display_px', 'left_display'), f'row {number} left')
            right = _finite(_field(row, 'right_display_px', 'right_display'), f'row {number} right')
            if not 0 <= left < right < width:
                raise ValueError(f'Rail row {number} limits are reversed or outside original pixels')
            if 'axis_display_px' in row and row['axis_display_px'] not in ('', None):
                axis = _finite(row['axis_display_px'], f'row {number} axis')
                if abs(axis - (left + right) / 2) > 1e-06:
                    raise ValueError(f'Rail row {number} axis is not the boundary midpoint')
            item.update(left=left, right=right)
        parsed.append(item)
        last_y, last_segment = (y, sid)
    characteristic_spacing = None
    if max_vertical_gap_px is None:
        if spacings:
            ordered = sorted(spacings)
            lower_half = ordered[:(len(ordered) + 1) // 2]
            characteristic_spacing = float(np.median(lower_half))
            gap_limit = min(16.0, 2.0 * characteristic_spacing)
        else:
            gap_limit = 16.0
        gap_method = '2x_median_lower_half_spacing_capped_at_16px'
    else:
        gap_limit = _finite(max_vertical_gap_px, 'max_vertical_gap_px')
        if gap_limit <= 0:
            raise ValueError('max_vertical_gap_px must be positive')
        gap_method = 'explicit'
    corridor = np.zeros((height, width), dtype=bool)
    support = np.zeros_like(corridor)
    spans: list[dict[str, Any]] = []
    gap_breaks: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None

    def draw_row(y: int, left: float, right: float) -> None:
        support[y, :] = True
        corridor[y, math.ceil(left):math.floor(right) + 1] = True
    for item in parsed:
        if not item['valid']:
            previous = None
            continue
        y, left, right = (item['y'], item['left'], item['right'])
        connect = previous is not None and previous['segment_index'] == item['segment_index']
        if connect:
            delta = y - previous['y']
            if delta > gap_limit:
                gap_breaks.append({'segment_index': item['segment_index'], 'y_before': previous['y'], 'y_after': y, 'gap_px': delta})
                connect = False
        if connect:
            for yi in range(previous['y'] + 1, y):
                fraction = (yi - previous['y']) / (y - previous['y'])
                draw_row(yi, previous['left'] + fraction * (left - previous['left']), previous['right'] + fraction * (right - previous['right']))
            spans[-1]['y_last'] = y
            spans[-1]['sample_count'] += 1
        else:
            spans.append({'source_segment_index': item['segment_index'], 'y_first': y, 'y_last': y, 'sample_count': 1})
        draw_row(y, left, right)
        previous = item
    metadata = {'coordinates': 'original_image_pixel_centres', 'units': 'original_image_pixels', 'profile_kind': 'display', 'boundary_inclusion': 'left <= integer_x <= right', 'interpolation': 'linear_between_adjacent_valid_samples_in_same_segment', 'extrapolation': False, 'gap_limit_method': gap_method, 'characteristic_spacing_px': characteristic_spacing, 'max_vertical_gap_px': gap_limit, 'gap_breaks': gap_breaks, 'input_rows': len(parsed), 'valid_sample_rows': sum((item['valid'] for item in parsed)), 'invalid_sample_rows': sum((not item['valid'] for item in parsed)), 'input_segments': len(seen_segments), 'observed_spans': spans, 'supported_rows': int(np.count_nonzero(support[:, 0])), 'corridor_pixel_count': int(np.count_nonzero(corridor)), 'physical_intrusion_assessed': False}
    return (corridor, support, metadata)

def analyze_object_mask(mask: Any, corridor: Any, support: Any) -> dict[str, Any]:
    """Measure real-mask overlap and distinguish incomplete rail observations.

    ``support`` means the corridor can be assessed at that pixel. For profiles
    created above it spans the full width of each observed image row. A zero
    overlap on partial support must not be reported as an object outside rails.
    With no supported object pixels, overlap fields are None, not measured zero.
    """
    import numpy as np
    import cv2
    obj, rail, known = (_binary(mask, 'mask'), _binary(corridor, 'corridor'), _binary(support, 'support'))
    if obj.shape != rail.shape or obj.shape != known.shape:
        raise ValueError('Object, corridor and support masks must share original image dimensions')
    if np.any(rail & ~known):
        raise ValueError('Corridor pixels cannot lie outside observed support')
    count = int(np.count_nonzero(obj))
    supported = int(np.count_nonzero(obj & known))
    overlap = int(np.count_nonzero(obj & rail))
    if count == 0:
        status, relation, reason = ('empty_mask', 'indeterminate', 'empty_object_mask')
    elif supported == 0:
        status, relation, reason = ('none', 'indeterminate', 'no_observed_corridor_support_at_object')
    elif supported < count:
        status = 'partial'
        relation = 'overlap_observed' if overlap else 'indeterminate'
        reason = 'overlap_on_partial_support' if overlap else 'no_overlap_on_partial_support'
    else:
        status = 'full'
        relation = 'overlap_observed' if overlap else 'no_overlap_observed'
        reason = 'overlap_on_full_support' if overlap else 'no_overlap_on_full_support'
    return {'mask_valid': bool(count), 'mask_pixel_count': count, 'support_pixel_count': supported, 'unsupported_pixel_count': count - supported, 'support_fraction': supported / count if count else None, 'support_status': status, 'overlap_pixel_count': overlap if supported else None, 'overlap_fraction': overlap / count if supported else None, 'overlap_fraction_supported': overlap / supported if supported else None, 'relation_2d': relation, 'relation_reason': reason, 'complete_relation_assessment': bool(count and supported == count), 'touches_image_border': bool(obj[0].any() or obj[-1].any() or obj[:, 0].any() or obj[:, -1].any()), 'physical_intrusion_assessed': False}

def reconstruct_mask(contours: list[dict[str, Any]], width: int, height: int) -> np.ndarray:
    """Rebuild a binary raster from this module's contour hierarchy, including holes.

    This is raster drawing, not filling independent exterior polygons: a hole's
    contour is on neighbouring foreground pixel centres. Drawing all contours
    together with their hierarchy is required for exact OpenCV reconstruction.
    """
    import numpy as np
    import cv2
    width, height = (_integer(width, 'width', 1), _integer(height, 'height', 1))
    raster = np.zeros((height, width), dtype=np.uint8)
    if not contours:
        return raster.astype(bool)
    arrays: list[np.ndarray] = []
    children: dict[int | None, list[int]] = {}
    hierarchy = np.full((1, len(contours), 4), -1, dtype=np.int32)
    for index, contour in enumerate(contours):
        if _integer(contour.get('contour_id'), 'contour_id') != index:
            raise ValueError('Contour IDs must be contiguous and in export order')
        parent = contour.get('parent_contour_id')
        if parent is not None:
            parent = _integer(parent, 'parent_contour_id')
            if parent >= index:
                raise ValueError('Contour parents must precede their children')
        points = np.asarray(contour.get('points'))
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            raise ValueError('Contour points must be a nonempty list of xy pairs')
        if points.dtype.kind not in 'iuf' or not np.isfinite(points).all():
            raise ValueError('Contour points must be finite integer pixel centres')
        if not np.equal(points, np.floor(points)).all():
            raise ValueError('Contour pixel centres must be integers')
        if not ((points[:, 0] >= 0).all() and (points[:, 0] < width).all() and (points[:, 1] >= 0).all() and (points[:, 1] < height).all()):
            raise ValueError('Contour coordinates are outside original image pixels')
        arrays.append(np.ascontiguousarray(points, dtype=np.int32).reshape(-1, 1, 2))
        hierarchy[0, index, 3] = -1 if parent is None else parent
        children.setdefault(parent, []).append(index)
    for parent, siblings in children.items():
        if parent is not None:
            hierarchy[0, parent, 2] = siblings[0]
        for pos, index in enumerate(siblings):
            if pos:
                hierarchy[0, index, 1] = siblings[pos - 1]
            if pos + 1 < len(siblings):
                hierarchy[0, index, 0] = siblings[pos + 1]
    cv2.drawContours(raster, arrays, -1, 1, thickness=cv2.FILLED, lineType=cv2.LINE_8, hierarchy=hierarchy)
    return raster.astype(bool)

def extract_contours(mask: Any) -> list[dict[str, Any]]:
    """Export exact OpenCV pixel-centre boundaries with every hole/component.

    RETR_TREE preserves nested holes/islands, CHAIN_APPROX_NONE keeps every
    raster boundary step. Foreground connectivity is 8. Exterior contours with
    even hierarchy depth identify distinct foreground components; holes inherit
    their exterior parent's component ID. Empty masks return []. Single pixels
    and thin lines remain degenerate contours rather than fabricated polygons.

    The complete hierarchy is rasterized back and checked against the source
    mask before returning; any lossy result raises an exception.
    """
    import numpy as np
    import cv2
    binary = _binary(mask, 'mask')
    raw, hierarchy = cv2.findContours(binary.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    result: list[dict[str, Any]] = []
    next_component = 0
    for index, points in enumerate(raw):
        parent_index = int(hierarchy[0, index, 3])
        parent = None if parent_index < 0 else parent_index
        depth = 0 if parent is None else result[parent]['depth'] + 1
        hole = bool(depth % 2)
        if hole:
            component = result[parent]['component_id']
        else:
            component = next_component
            next_component += 1
        xy = points.reshape(-1, 2)
        kind = 'point' if len(xy) == 1 else 'polyline' if cv2.contourArea(points) == 0 else 'polygon'
        result.append({'contour_id': index, 'component_id': component, 'parent_contour_id': parent, 'is_hole': hole, 'depth': depth, 'closed': True, 'boundary_kind': kind, 'points': xy.tolist()})
    restored = reconstruct_mask(result, binary.shape[1], binary.shape[0])
    if not np.array_equal(restored, binary):
        raise ValueError('Contour hierarchy did not reconstruct the original binary mask exactly')
    return result

def crop_for_corridor(corridor, padding=0.15):
    import numpy as np
    yy, xx = np.nonzero(corridor)
    if not len(xx):
        return None
    h, w = corridor.shape
    x0, x1 = (int(xx.min()), int(xx.max()) + 1)
    y0, y1 = (int(yy.min()), int(yy.max()) + 1)
    px = max(32, math.ceil((x1 - x0) * padding))
    py = max(16, math.ceil((y1 - y0) * padding))
    return [max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)]

def predict_instances(model, bgr, source, imgsz, confidence, device, crop=None):
    import numpy as np
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = crop or [0, 0, w, h]
    view = bgr[y0:y1, x0:x1]
    result = model.predict(view, imgsz=imgsz, conf=confidence, iou=0.5, nms=True, retina_masks=True, max_det=100, device=device, verbose=False, save=False, save_txt=False, save_crop=False)[0]
    if bool(model.predictor.model.end2end):
        raise ValueError('Conventional NMS backend required')
    boxes = result.boxes.data.cpu().numpy()
    if not len(boxes):
        if result.masks is not None and len(result.masks):
            raise ValueError('Masks without boxes')
        return ([], 0)
    if result.masks is None:
        raise ValueError('Detector returned boxes without instance masks')
    masks = result.masks.data.cpu().numpy()
    if masks.shape != (len(boxes), y1 - y0, x1 - x0):
        raise ValueError('Native mask dimensions mismatch')
    if not np.isin(masks, (0, 1)).all():
        raise ValueError('Expected binary native masks, not unthresholded logits')
    instances = []
    empty = 0
    for index, (box, local) in enumerate(zip(boxes, masks)):
        cls = int(box[5])
        score = float(box[4])
        if not np.isfinite(box).all() or not 0 <= score <= 1 or float(box[5]) != cls:
            raise ValueError('Invalid prediction')
        name = str(result.names[cls])
        local = local.astype(bool, copy=False)
        if not local.any():
            empty += 1
            continue
        mask = np.zeros((h, w), dtype=bool)
        mask[y0:y1, x0:x1] = local
        yy, xx = np.nonzero(mask)
        bounds = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        touches_crop = bool(crop and (x0 > 0 and local[:, 0].any() or (x1 < w and local[:, -1].any()) or (y0 > 0 and local[0, :].any()) or (y1 < h and local[-1, :].any())))
        instances.append({'model_source': source, 'class_id': cls, 'class_name': name, 'confidence_score': score, 'raw_detection_index': index, 'mask': mask, 'mask_bbox': bounds, 'model_bbox_original_px': [float(box[0] + x0), float(box[1] + y0), float(box[2] + x0), float(box[3] + y0)], 'inference_crop_xyxy': crop, 'touches_crop_border': touches_crop})
    return (instances, empty)

def merge_instances(public, litter, threshold=0.6):
    """Keep established public masks over duplicate litter hypotheses, not score calibration."""
    import numpy as np
    kept = list(public)
    audit = []
    for obj in litter:
        duplicate = None
        for j, ref in enumerate(public):
            a, b = (obj['mask_bbox'], ref['mask_bbox'])
            if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
                continue
            inter = int(np.count_nonzero(obj['mask'] & ref['mask']))
            union = int(np.count_nonzero(obj['mask'] | ref['mask']))
            iou = inter / union if union else 0.0
            if iou > threshold:
                duplicate = {'litter_raw_detection_index': obj['raw_detection_index'], 'public_raw_detection_index': ref['raw_detection_index'], 'mask_iou': iou, 'rule': 'public_mask_precedence_for_cross_model_duplicate'}
                break
        if duplicate:
            audit.append(duplicate)
        else:
            kept.append(obj)
    return (kept, audit)

COMMON_FIELDS = ['video', 'frame', 'frame_video', 'temps_s', 'timestamp_s', 'image_width', 'image_height']
ANALYSIS_FIELDS = ['mask_pixel_count', 'support_pixel_count', 'unsupported_pixel_count', 'support_fraction',
                   'support_status', 'overlap_pixel_count', 'overlap_fraction', 'overlap_fraction_supported',
                   'relation_2d', 'relation_reason', 'complete_relation_assessment', 'touches_image_border']
CSV_FIELDS = COMMON_FIELDS + [
    'frame_status', 'objects_detected', 'rail_supported_rows', 'corridor_pixel_count',
    'observation_id', 'model_source', 'raw_detection_index', 'class_id', 'class_name', 'confidence_score',
    *ANALYSIS_FIELDS, 'touches_crop_border', 'duplicate_suppressed', 'duplicate_of', 'duplicate_mask_iou',
    'mask_x_min_px', 'mask_y_min_px', 'mask_x_max_px_exclusive', 'mask_y_max_px_exclusive',
    'full_contours_json', 'intersection_contours_json', 'rail_checkpoint_sha256',
    'public_model_sha256', 'litter_model_sha256', 'public_conf', 'litter_conf', 'public_imgsz', 'litter_imgsz',
    'litter_status', 'empty_mask_instances',
    'coordinate_space', 'time_basis', 'max_vertical_gap_px', 'interpolation', 'physical_intrusion_assessed',
]


def _valid(value):
    if value in (0, '0', False):
        return False
    if value in (1, '1', True):
        return True
    raise ValueError('valid doit valoir 0 ou 1.')


def rail_corridor(rails, max_vertical_gap_px=None):
    """Adapt the shared rail result without changing its boundaries or gap IDs."""
    width = _integer(rails['image_width'], 'image_width', 1)
    height = _integer(rails['image_height'], 'image_height', 1)
    rows = list(rails['rows'])
    valid_ids = [_integer(r['segment_id'], 'segment_id') for r in rows if _valid(r['valid'])]
    next_unused = max(valid_ids, default=-1) + 1
    adapted = []
    for i, row in enumerate(rows):
        valid = _valid(row['valid'])
        adapted.append(dict(y_px=row['y'], segment_index=row['segment_id'] if valid else next_unused + i,
                            display_valid=valid, left_display_px=row.get('x_rail_gauche'),
                            right_display_px=row.get('x_rail_droit'), axis_display_px=row.get('x_centre')))
    return corridor_from_rows(adapted, width, height, max_vertical_gap_px)


class Gabarit2D:
    """Analyze masks already predicted by the shared pipeline; no file writes.

    Each object is a dict with mask (binary H,W), class_name, and optionally
    class_id, confidence_score and model_source. Bounding boxes alone are rejected.
    ObjectDetector output is also accepted, including its provenance/duplicate audit.
    """
    def __init__(self, max_vertical_gap_px=None):
        self.max_vertical_gap_px = max_vertical_gap_px

    def analyze(self, rails, detections):
        import numpy as np
        corridor, support, summary = rail_corridor(rails, self.max_vertical_gap_px)
        info = dict(rails['metadata'])
        if not {'video', 'frame', 'frame_video', 'temps_s'} <= info.keys():
            raise ValueError('Métadonnées de frame requises pour le gabarit.')
        height, width = corridor.shape
        if any(k in info and int(info[k]) != v for k, v in [('image_width', width), ('image_height', height)]):
            raise ValueError('Dimensions des métadonnées incompatibles avec les rails.')
        context = detections.get('context', {}) if isinstance(detections, Mapping) else {}
        objects = list(detections['objects'] if isinstance(detections, Mapping) else detections)
        count = sum(not o.get('duplicate_suppressed', False) for o in objects)
        base = dict(frame_status='processed', objects_detected=count,
                    rail_supported_rows=summary['supported_rows'], corridor_pixel_count=summary['corridor_pixel_count'],
                    rail_checkpoint_sha256=rails.get('checkpoint_sha256'),
                    public_model_sha256=context.get('public_model_sha256'), litter_model_sha256=context.get('litter_model_sha256'),
                    **{k: context.get(k) for k in ('public_conf', 'litter_conf', 'public_imgsz', 'litter_imgsz')},
                    litter_status=context.get('litter_status', 'provided_by_pipeline'),
                    empty_mask_instances=context.get('empty_mask_instances', 0),
                    coordinate_space='input_image_pixels', time_basis=info.get('time_basis', 'provided_by_pipeline'),
                    max_vertical_gap_px=summary['max_vertical_gap_px'], interpolation=summary['interpolation'],
                    physical_intrusion_assessed=False)
        rows = []
        for i, obj in enumerate(objects):
            if 'mask' not in obj:
                raise ValueError('Masque objet requis : une boîte YOLO ne remplace pas sa silhouette.')
            mask = _binary(obj['mask'], 'object mask')
            analysis = analyze_object_mask(mask, corridor, support)
            score = obj.get('confidence_score')
            if score is not None:
                score = _finite(score, 'confidence_score')
                if not 0 <= score <= 1:
                    raise ValueError('Score objet hors [0,1].')
            name = str(obj.get('class_name', 'unknown'))
            class_id = obj.get('class_id')
            if class_id is not None:
                class_id = _integer(class_id, 'class_id')
            yy, xx = np.nonzero(mask)
            bounds = [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1] if len(xx) else [None]*4
            rows.append(dict(base, observation_id=f"{info['video']}:{info['frame_video']}:o{i:04d}",
                             model_source=obj.get('model_source', 'shared_pipeline'), raw_detection_index=obj.get('raw_detection_index'), class_id=class_id,
                             class_name=name, confidence_score=score, **{k: analysis[k] for k in ANALYSIS_FIELDS},
                             touches_crop_border=obj.get('touches_crop_border', False),
                             duplicate_suppressed=bool(obj.get('duplicate_suppressed', False)),
                             duplicate_of=obj.get('duplicate_of'), duplicate_mask_iou=obj.get('duplicate_mask_iou'),
                             mask_x_min_px=bounds[0], mask_y_min_px=bounds[1],
                             mask_x_max_px_exclusive=bounds[2], mask_y_max_px_exclusive=bounds[3],
                             full_contours_json=json.dumps(extract_contours(mask), separators=(',', ':')),
                             intersection_contours_json=json.dumps(extract_contours(mask & corridor), separators=(',', ':'))))
        if not rows:
            rows.append(dict(base, frame_status='no_object_observation', relation_2d='indeterminate',
                             relation_reason='no_object_observation', full_contours_json='[]', intersection_contours_json='[]'))
        return dict(metadata=info, image_width=width, image_height=height, rows=rows, rail_summary=summary)


class ObjectDetector:
    """Optional existing public/litter instance models, loaded once.

    No image/video/TXT is saved. Existing segmentation masks can instead be passed
    straight to Gabarit2D, avoiding a second object detector in the shared pipeline.
    """
    def __init__(self, public_model, litter_model=None, device='auto', public_conf=.25,
                 litter_conf=.25, public_imgsz=960, litter_imgsz=640):
        paths = [Path(public_model).resolve()]
        if litter_model:
            paths.append(Path(litter_model).resolve())
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        if device not in ('auto', 'cpu', 'cuda', 'mps'):
            raise ValueError('Device attendu : auto, cpu, cuda ou mps.')
        if any(not math.isfinite(c) or not 0 < c <= 1 for c in (public_conf, litter_conf)):
            raise ValueError('Scores de détection attendus dans ]0,1].')
        self.sizes = [_integer(public_imgsz, 'public_imgsz', 32), _integer(litter_imgsz, 'litter_imgsz', 32)]
        if any(size % 32 for size in self.sizes):
            raise ValueError('Tailles YOLO multiples de 32 requises.')
        import torch
        from ultralytics import YOLO
        self.device = device if device != 'auto' else (
            'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.models = [YOLO(str(path), task='segment') for path in paths]
        if any(model.task != 'segment' for model in self.models):
            raise ValueError('Poids de segmentation d’instances requis.')
        if len(self.models) > 1 and dict(self.models[1].names) != {0: 'dechet'}:
            raise ValueError('Modèle déchets à une classe dechet attendu.')
        self.hashes = []
        for path in paths:
            with path.open('rb') as handle:
                self.hashes.append(hashlib.file_digest(handle, 'sha256').hexdigest())
        self.confidences = [public_conf, litter_conf]

    def detect(self, image_rgb, rails):
        import cv2
        import numpy as np
        image = np.asarray(image_rgb)
        if image.dtype != np.uint8 or image.shape != (int(rails['image_height']), int(rails['image_width']), 3):
            raise ValueError('Image RGB uint8 et rails aux mêmes dimensions requis.')
        if hasattr(image_rgb, 'mode') and image_rgb.mode != 'RGB':
            raise ValueError('Image PIL RGB requise.')
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        public, empty_public = predict_instances(self.models[0], bgr, 'public', self.sizes[0], self.confidences[0], self.device)
        litter, empty_litter, status = [], 0, 'not_requested'
        if len(self.models) > 1:
            corridor, _, _ = rail_corridor(rails)
            crop = crop_for_corridor(corridor)
            status = 'processed_corridor_crop' if crop else 'skipped_no_observed_corridor'
            if crop:
                litter, empty_litter = predict_instances(self.models[1], bgr, 'litter', self.sizes[1], self.confidences[1], self.device, crop)
        merged, audit = merge_instances(public, litter)
        # Preserve suppressed hypotheses in the same CSV, flagged for exclusion.
        for record in audit:
            obj = dict(next(o for o in litter if o['raw_detection_index'] == record['litter_raw_detection_index']))
            obj.update(duplicate_suppressed=True, duplicate_of=f"public:{record['public_raw_detection_index']}",
                       duplicate_mask_iou=record['mask_iou'])
            merged.append(obj)
        return dict(objects=merged, context=dict(public_model_sha256=self.hashes[0],
                    litter_model_sha256=self.hashes[1] if len(self.hashes)>1 else None,
                    public_conf=self.confidences[0], litter_conf=self.confidences[1] if len(self.models)>1 else None,
                    public_imgsz=self.sizes[0], litter_imgsz=self.sizes[1] if len(self.models)>1 else None,
                    litter_status=status, empty_mask_instances=empty_public+empty_litter))


def iter_rails_csv(path):
    """Read the CSV produced by detection_rails.py, one complete frame at a time."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        first_line = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=';' if ';' in first_line else ',')
        required = set(COMMON_FIELDS) | {'segment_id', 'y', 'valid', 'x_rail_gauche', 'x_rail_droit', 'x_centre'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('CSV attendu : sortie de detection_rails.py.')
        for _, group in itertools.groupby(reader, key=lambda r: (r['video'], r['frame_video'])):
            rows = list(group)
            first = rows[0]
            if any(any(r[k] != first[k] for k in COMMON_FIELDS) for r in rows):
                raise ValueError('Métadonnées contradictoires au sein d’une frame rails.')
            info = {k: first[k] for k in ['video', 'frame', 'frame_video', 'temps_s']}
            info['time_basis'] = first.get('time_basis', 'provided_by_pipeline')
            yield dict(metadata=info, image_width=_integer(first['image_width'], 'image_width', 1),
                       image_height=_integer(first['image_height'], 'image_height', 1), rows=rows,
                       checkpoint_sha256=first.get('checkpoint_sha256'))


def export_csv(results, output_csv, *, delimiter=';'):
    """One final CSV only, including empty-frame records and full contour cells."""
    if delimiter not in (';', ','):
        raise ValueError('Séparateur attendu : point-virgule ou virgule.')
    destination = Path(output_csv).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name+'.partial')
    previous, seen = {}, set()
    with partial.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, delimiter=delimiter)
        writer.writeheader()
        for result in results:
            info = result['metadata']
            video, frame = info['video'], info['frame']
            index = _integer(info['frame_video'], 'frame_video')
            seconds = _finite(info['temps_s'], 'temps_s')
            if not isinstance(video, str) or not video or not isinstance(frame, str) or not frame or seconds < 0:
                raise ValueError('Identité ou temps de frame invalide.')
            if (video, frame) in seen or index <= previous.get(video, -1):
                raise ValueError('Frame dupliquée ou désordonnée.')
            if not result['rows']:
                raise ValueError('Une frame doit contenir un objet ou une ligne no_object_observation.')
            seen.add((video, frame)); previous[video] = index
            common = dict(video=video, frame=frame, frame_video=index, temps_s=info['temps_s'],
                          timestamp_s=info['temps_s'], image_width=result['image_width'], image_height=result['image_height'])
            writer.writerows(dict(common, **row) for row in result['rows'])
        if not seen:
            raise ValueError('Aucune frame à exporter.')
    os.link(partial, destination)
    partial.unlink()
    return destination


def process_dataset(dataset, rails_csv, detector, output_csv, *, delimiter=';'):
    """Reuse the rail CSV and common frames; do not recompute rails or preprocessing."""
    from detection_rails import iter_dataset
    analyzer = Gabarit2D()
    def results():
        for entry, rails in itertools.zip_longest(iter_dataset(dataset), iter_rails_csv(rails_csv)):
            if entry is None or rails is None:
                raise ValueError('Le CSV rails et le preprocessing ne couvrent pas les mêmes frames.')
            image, info = entry
            saved = rails['metadata']
            if any(str(info[k]) != str(saved[k]) for k in ['video', 'frame', 'frame_video']):
                raise ValueError('La frame du CSV rails ne correspond pas à celle du preprocessing.')
            if abs(float(info['temps_s'])-float(saved['temps_s'])) > 1e-9:
                raise ValueError('Temps rails/preprocessing différents.')
            if (rails['image_width'], rails['image_height']) != image.shape[1::-1]:
                raise ValueError('Dimensions rails/preprocessing différentes.')
            yield analyzer.analyze(rails, detector.detect(image, rails))
    return export_csv(results(), output_csv, delimiter=delimiter)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--rails-csv', type=Path, required=True)
    p.add_argument('--public-model', type=Path, required=True)
    p.add_argument('--litter-model', type=Path)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--public-conf', type=float, default=.25)
    p.add_argument('--litter-conf', type=float, default=.25)
    p.add_argument('--public-imgsz', type=int, default=960)
    p.add_argument('--litter-imgsz', type=int, default=640)
    p.add_argument('--delimiter', choices=[';', ','], default=';')
    a = p.parse_args()
    try:
        if a.csv.exists() or a.csv.with_name(a.csv.name+'.partial').exists():
            raise FileExistsError('CSV ou .partial existant : choisir une autre sortie.')
        detector = ObjectDetector(a.public_model, a.litter_model, a.device, a.public_conf,
                                  a.litter_conf, a.public_imgsz, a.litter_imgsz)
        print(f'CSV terminé : {process_dataset(a.dataset, a.rails_csv, detector, a.csv, delimiter=a.delimiter)}')
    except (ValueError, OSError, KeyError, ImportError) as exc:
        p.exit(1, f'Erreur : {exc}\n')


if __name__ == '__main__':
    main()
