"""Localise shiny badges in opponent colour space and verify their visible parts."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.image.shiny_views import MAP_SIZE

_DATA = Path(__file__).resolve().parents[2] / "assets/data"
_MAP_X, _MAP_Y = MAP_SIZE // 2, 123
_OPPONENT = np.array([[1, -1, 0], [1, 0, -1], [0.5, 0, 0]], dtype=np.float32)
_PURPLE = np.array([[108, 18, 155], [150, 174, 255]], np.uint8)
_GOLD = np.array([[6, 31, 150], [36, 230, 255]], np.uint8)
_PINK = np.array([[143, 30, 175], [175, 150, 255]], np.uint8)
_JITTER = np.ones((3, 3), np.uint8)
_WINDOW = np.ones((7, 7), np.uint8)
_NEARBY = np.ones((11, 11), np.uint8)


def opponent(image):
    return cv2.transform(image.astype(np.float32), _OPPONENT)


@lru_cache(maxsize=2)
def profile(minimap):
    with np.load(_DATA / "shiny_profiles.npz", allow_pickle=False) as data:
        return opponent(data["minimap" if minimap else "field"])


def _regions(image):
    h, w = image.shape[:2]
    small = cv2.resize(image, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(hsv, _PURPLE[0], _PURPLE[1])
    gold = cv2.inRange(hsv, _GOLD[0], _GOLD[1])
    pink = cv2.inRange(hsv, _PINK[0], _PINK[1])
    # The base or the ear can be occluded. This only limits the search area.
    nearby = cv2.dilate(gold | pink, _NEARBY)
    count = cv2.boxFilter(purple, cv2.CV_16U, (6, 6), normalize=False, borderType=cv2.BORDER_CONSTANT)
    mask = (count >= 8 * 255).astype(np.uint8) & nearby
    if cv2.countNonZero(mask):
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            yield tuple(n * 2 for n in cv2.boundingRect(contour))


def primary_cutoff(minimap: bool) -> float:
    return 0.48 if minimap else 0.585


def colour_peaks(image, minimap, cutoff=None):
    """Match only colour-connected regions. Yield pixel centres in the native view."""
    if cutoff is None:
        cutoff = primary_cutoff(minimap)
    model = profile(minimap)
    h, w = model.shape[:2]
    ry, rx = h // 2, w // 2
    seen = set()
    for x, y, width, height in _regions(image):
        left, top = max(0, x - rx - 4), max(0, y - ry - 4)
        patch = image[top : y + height + ry + 4, left : x + width + rx + 4]
        if patch.shape[0] < h or patch.shape[1] < w:
            continue
        response = cv2.matchTemplate(opponent(patch), model, cv2.TM_CCOEFF_NORMED)
        if cv2.minMaxLoc(response)[1] < cutoff:
            continue
        peaks = (response >= cutoff) & (response == cv2.dilate(response, _WINDOW))
        for i, j in zip(*np.nonzero(peaks), strict=True):
            point = left + int(j) + rx, top + int(i) + ry
            if point not in seen:
                seen.add(point)
                yield *point, float(response[i, j])


def descriptors(chips, minimap):
    """Use identical spatial, centred and edge features for training and inference."""
    radius = 8 if minimap else 6
    patches = chips[:, 14 - radius : 19 + radius, 16 - radius : 17 + radius]
    pixels = np.stack([cv2.resize(p, (11, 13), interpolation=cv2.INTER_AREA) for p in patches])
    b, g, r = pixels.astype(np.float32).transpose(3, 0, 1, 2)
    colours = np.stack((b - g, b - r, 0.65 * (b - 160)), axis=-1)
    values = np.clip(colours / 85, -1.2, 1.2)
    centred = values - values.mean(axis=(1, 2), keepdims=True)
    dx = values[:, 1:-1, 2:] - values[:, 1:-1, :-2]
    dy = values[:, 2:, 1:-1] - values[:, :-2, 1:-1]
    return np.concatenate([a.reshape(len(chips), -1) for a in (values, centred, np.abs(dx), np.abs(dy))], axis=1)


def high_pass(image):
    values = image.astype(np.float32)
    return values - cv2.GaussianBlur(values, (7, 7), 1.6)


@dataclass(frozen=True)
class Candidate:
    x: int
    y: int
    similarity: float
    independent: bool
    partial: bool = False
    scale: float = 1.0

    def separated_from(self, others, distance):
        return all((self.x - p.x) ** 2 + (self.y - p.y) ** 2 >= distance**2 for p in others)


@lru_cache(maxsize=1)
def _verifier():
    with np.load(_DATA / "shiny_verifier.npz", allow_pickle=False) as data:
        return data["weights"], float(data["bias"]), high_pass(data["minimap"])


@lru_cache(maxsize=2)
def _parts(minimap):
    # Derive the spatial support from the actual training median in each view.
    bg, br, _ = profile(minimap).transpose(2, 0, 1)
    blue = (br > 52) & (bg > 45)
    pink = (bg - br >= 12) & (br > -10) & ~blue
    gold = br < -30
    return np.stack([mask / mask.sum() for mask in (blue, pink, gold)]).astype(np.float32)


def _evidence(chips, minimap):
    model = profile(minimap)
    h, w = model.shape[:2]
    top, left = 16 - h // 2, 16 - w // 2
    b, g, r = chips[:, top : top + h, left : left + w].astype(np.float32).transpose(3, 0, 1, 2)
    actual = np.stack((b - g, b - r, b * 0.5), axis=-1)
    # Bounded per-pixel support prevents a few occluded pixels from dominating a part.
    affinity = np.exp(-np.square(actual - model).sum(axis=3) / (2 * 40**2))
    masks = _parts(minimap)
    blue, pink, gold = np.einsum("nhw,khw->kn", affinity, masks)
    # Compare interior columns so that a horizontal band cannot borrow an
    # unrelated edge at the boundary of the crop.
    variation = np.abs(actual[:, :, 3:-2] - actual[:, :, 2:-3]).mean(axis=(1, 2, 3))
    visible = (
        (variation > 3)
        & (np.einsum("nhw,hw->n", b, masks[0]) >= 188)
        & (np.einsum("nhw,hw->n", b, masks[1]) >= 164)
        & (np.einsum("nhw,hw->n", b - g, masks[0]) >= 9)
        & (np.einsum("nhw,hw->n", r - g, masks[1]) >= -9)
    )
    if minimap:
        # When the pink ear is faint, use the warm colour of the base to reject foliage.
        visible &= (pink >= 0.40) | (np.einsum("nhw,hw->n", r - g, masks[2]) >= 0)
    separation = np.einsum("nhw,hw->n", b - r, masks[0] - masks[1])
    return blue, pink, gold, visible, separation


def _map_outline(image, x, y):
    """Verify the outline and chevron at the same location, allowing a pixel of jitter."""
    chip = high_pass(cv2.getRectSubPix(image, (43, 43), (x, y)))
    template = _verifier()[2]
    # The training crop is centred at (12, 15) and extends below the badge.
    outline = cv2.matchTemplate(chip[4:43, 7:36], template, cv2.TM_CCOEFF_NORMED)
    foot = cv2.matchTemplate(chip[24:42, 11:30], template[20:34, 4:19], cv2.TM_CCOEFF_NORMED)
    return bool(np.any((outline >= 0.32) & (cv2.dilate(foot, _JITTER) >= 0.42)))


def _classify(image, peaks, minimap, *, mining):
    chips = np.stack([cv2.getRectSubPix(image, (33, 33), (x, y)) for x, y, _ in peaks])
    similarity = np.asarray([p[2] for p in peaks])
    weights, bias, _ = _verifier()
    margin = descriptors(chips, minimap) @ weights + bias
    blue, pink, gold, visible, separation = _evidence(chips, minimap)
    # A clear contour can survive washout. Conversely, three well aligned
    # parts can survive compression, scaling, or an occluded outer edge.
    shape = (margin >= 1.55) & (pink > 0.20) & (gold > 0.15)
    if minimap:
        shape &= blue > 0.20
    colour = (blue >= 0.55) & (pink >= 0.50) & (gold >= 0.36)
    combined = (margin >= 1) & (blue >= 0.36) & (pink >= 0.46) & (gold >= 0.32)
    # A blue tile in a gold frame can fit both colour masks but has no
    # transition from blue to pink. Require context when the ears blend.
    parts = (colour & (margin >= -0.60)) | combined
    if not minimap:
        parts &= separation >= 16
    independent = visible & (shape | parts)
    supported = visible & (margin >= -0.95) & (blue >= 0.21) & (pink >= 0.25) & (gold > 0.10)
    supported &= (margin >= 0) | (pink > 0.44)
    # Allow colour to compensate for map overlays. In the field a light
    # column above a ring can match all three colours. Require the enlarged
    # contour to qualify a poor native-scale shape for review.
    ambiguous = visible & colour & (margin >= -1.2) & ~supported
    if minimap:
        supported |= ambiguous
    else:
        for i in np.flatnonzero(ambiguous):
            supported[i] = _large_alignment(chips[i], False)[0] >= 0.90
    # An occluder across the top can dim the ears, and one across the
    # bottom can hide the gold base. A distinct blue-to-pink transition
    # and two surviving parts can request verification, never a direct hit.
    ears = (blue >= 0.55) & (pink >= 0.50)
    base = (gold >= 0.40) & (np.maximum(blue, pink) >= 0.30)
    distinct_colours = separation >= 24
    supported |= (similarity >= 0.68) & (margin >= -0.75) & distinct_colours & (ears | base)
    # A lower correlation peak can come from a partly covered badge. Retain
    # it for local review only when two different parts are still supported.
    count = (blue > 0.20).astype(np.uint8) + (pink > 0.20) + (gold > 0.20)
    recovery = (count >= 2) & (np.maximum(blue, pink) >= 0.30)
    recovery &= (margin >= -2.25) | ((margin >= -2.8) & (separation >= 10))
    if not mining:
        # Mine more lookalikes than we ask the network to process at runtime.
        recovery &= separation >= 0
        if not minimap:
            recovery &= separation + 10 * margin >= -5
            # A white spawn flash can retain a pink edge and gold foot but
            # obliterate the blue half. Wait for a frame with a visible core.
            washed = np.flatnonzero(recovery & (blue < 0.10))
            if washed.size:
                core = chips[washed, 9:24, 11:22]
                recovery[washed] &= (core.min(axis=3) > 235).mean(axis=(1, 2)) <= 0.40
    if minimap and not mining:
        # Compression can hurt the SVM score while preserving the blue-to-pink
        # transition. A wing lacking both cues needs CNN review.
        independent &= (margin >= 0) | distinct_colours
        # When a pulse washes out the centre, the unoccluded outer edges
        # and the map-only chevron can still confirm the position.
        balanced = (blue >= 0.36) & (pink >= 0.44) & (margin >= -0.95)
        bright = (blue >= 0.15) & (pink >= 0.20) & (margin >= 1.55)
        outline = visible & (gold >= 0.52) & distinct_colours & (balanced | bright)
        for i in np.flatnonzero(outline & ~independent & (similarity >= primary_cutoff(True))):
            independent[i] = _map_outline(image, *peaks[i][:2])
    primary = (independent | supported) & (similarity >= primary_cutoff(minimap))
    return independent, primary, recovery


def _inside_minimap(x, y):
    # Same disk as the reviewed labels (47 px at 960x540), in the 256px crop.
    return (x - _MAP_X) ** 2 + (y - _MAP_Y) ** 2 <= 94**2


def _player_occlusion(image):
    # The player arrow can hide most of the head, but the gold base and
    # downward chevron below it remain in a fixed relationship on the HUD.
    if image.shape[:2] != (MAP_SIZE, MAP_SIZE):
        return
    x, y = _MAP_X - 37, _MAP_Y - 37
    patch = image[y : y + 75, x : x + 75]
    foot = _verifier()[2][20:34, 4:19]
    response = cv2.matchTemplate(high_pass(patch), foot, cv2.TM_CCOEFF_NORMED)
    peaks = (response >= 0.40) & (response == cv2.dilate(response, _WINDOW))
    for row, col in zip(*np.nonzero(peaks), strict=True):
        cx, cy = int(col) + 8, int(row) - 5
        if (cx - 37) ** 2 + (cy - 37) ** 2 > 22**2:
            continue
        chip = cv2.getRectSubPix(patch, (33, 33), (cx, cy))
        br = chip[:, :, 0].astype(np.int16) - chip[:, :, 2]
        # Require a visible blue left edge. A yellow ring around a hidden
        # body can otherwise have exactly the same foot.
        if np.count_nonzero(br[3:21, 7:14] > 24) < 34 or np.count_nonzero(br[4:20, 4:12] < -25) > 32:
            continue
        if _evidence(chip[None], True)[2][0] >= 0.46:
            yield Candidate(x + cx, y + cy, float(response[row, col]), True, partial=True)


@lru_cache(maxsize=2)
def _large_profile(minimap):
    size = (21, 27) if minimap else (17, 23)
    return cv2.resize(profile(minimap), size, interpolation=cv2.INTER_LINEAR)


def _large_alignment(chip, minimap):
    response = cv2.matchTemplate(opponent(chip), _large_profile(minimap), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(response)
    return score, x - response.shape[1] // 2, y - response.shape[0] // 2


@lru_cache(maxsize=1)
def _field_scales():
    return (
        (4 / 3, cv2.resize(profile(False), (15, 21))),
        (1.5, _large_profile(False)),
        (1.8, cv2.resize(profile(False), (21, 27))),
    )


def _large_field_badge(image, peak):
    """Choose the smallest enlarged core that improves the fit and passes the native check."""
    patch = opponent(chip_at(image, peak))
    for scale, template in _field_scales():
        response = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(response)
        if score < max(0.90, peak.similarity + 0.08):
            continue
        x = peak.x + u - response.shape[1] // 2
        y = peak.y + v - response.shape[0] // 2
        enlarged = Candidate(x, y, score, True, scale=scale)
        chip = chip_at(image, enlarged)[None]
        weights, bias, _ = _verifier()
        margin = (descriptors(chip, False) @ weights)[0] + bias
        blue, pink, gold, visible, separation = _evidence(chip, False)
        if (
            margin >= 1.55
            and visible[0]
            and blue[0] >= 0.55
            and pink[0] >= 0.50
            and gold[0] >= 0.36
            and separation[0] >= 16
        ):
            return enlarged
    return peak


def separate(peaks: list[Candidate], minimap: bool) -> list[Candidate]:
    """Resolve centres before scoring, keeping the distinct feet of overlapping badges."""
    hits = []
    for peak in sorted(peaks, key=lambda p: (p.independent, not p.partial, p.similarity), reverse=True):
        gap = 10 if minimap else (5 if peak.partial else 6)
        if peak.separated_from(hits, gap):
            hits.append(peak)
    return hits


def chip_at(image, peak: Candidate):
    # SVM and CNN must see the same field of view, including on enlarged badges.
    side = round(33 * peak.scale) | 1
    crop = cv2.getRectSubPix(image, (side, side), (peak.x, peak.y))
    return crop if side == 33 else cv2.resize(crop, (33, 33), interpolation=cv2.INTER_AREA)


def candidates(image, minimap, *, mining=False) -> tuple[list[Candidate], list[Candidate]]:
    """Return distinct primary centres and less certain alternatives for occluded badges."""
    peaks = list(colour_peaks(image, minimap, cutoff=0.40))
    full_map = minimap and not mining and image.shape[:2] == (MAP_SIZE, MAP_SIZE)
    if full_map:
        # An off-map peak must not suppress a weaker badge inside the disk.
        peaks = [p for p in peaks if _inside_minimap(p[0], p[1])]
    primary = []
    if peaks:
        direct, keep, recovery = _classify(image, peaks, minimap, mining=mining)
        for i in np.flatnonzero(keep):
            primary.append(Candidate(*peaks[i], bool(direct[i])))
    if minimap:
        primary.extend(_player_occlusion(image))
        # Matching a native core inside a larger badge can lock onto the base.
        if len(primary) == 1:
            peak = primary[0]
            if peak.independent and not peak.partial and peak.similarity < 0.92:
                score, dx, dy = _large_alignment(chip_at(image, peak), True)
                x, y = peak.x + dx, peak.y + dy
                if score >= max(0.90, peak.similarity + 0.08) and (not full_map or _inside_minimap(x, y)):
                    primary[0] = Candidate(x, y, peak.similarity, True)
    else:
        for anchor in tuple(primary):
            if anchor.independent:
                primary.extend(_neighbours(image, anchor))

    primary = separate(primary, minimap)
    if not minimap and not mining and len(primary) == 1:
        anchor = primary[0]
        if anchor.similarity < 0.85:
            anchor = primary[0] = _large_field_badge(image, anchor)
        if (
            anchor.scale == 1
            and anchor.independent
            and anchor.similarity >= 0.76
            and (neighbour := _overlap_neighbour(image, anchor))
        ):
            primary.append(neighbour)
    alternatives = []
    # A strong field contour can still be rejected by the reviewer.
    if peaks and (mining or not minimap or not any(p.independent for p in primary)):
        for i in np.flatnonzero(recovery):
            peak = Candidate(*peaks[i], False)
            if peak.separated_from(primary, 11 if minimap else 8):
                alternatives.append(peak)
    return primary, alternatives


def _neighbours(image, anchor):
    # In a stack of field badges the rear badge can lose its right ear.
    # Its left contour and gold foot must still have a separate maximum.
    patch = opponent(cv2.getRectSubPix(image, (35, 25), (anchor.x, anchor.y)))
    template = profile(False)
    left = cv2.matchTemplate(patch[:, :-5], template[:, :6], cv2.TM_CCOEFF_NORMED)
    # At enlarged scales the only maximum can be several pixels off-centre.
    # Require a visible contour at the original centre before looking for a second.
    if left[5, 12] < 0.80:
        return
    right = cv2.matchTemplate(patch[:, 5:], template[:, 5:], cv2.TM_CCOEFF_NORMED)
    for side, score in enumerate((left, right)):
        peaks = (score >= 0.85) & (score == cv2.dilate(score, _WINDOW))
        for i, j in zip(*np.nonzero(peaks), strict=True):
            dx, dy = int(j) - 12, int(i) - 5
            # When the second left ear is hidden, verify the exposed right
            # ear on the far side of the stack and its own pedestal.
            if side == 1:
                if not 5 <= dx <= 10 or abs(dy) > 4:
                    continue
            elif dx**2 + dy**2 < 6**2:
                continue
            x, y = anchor.x + dx, anchor.y + dy
            chip = cv2.getRectSubPix(image, (33, 33), (x, y))
            blue, pink, gold, visible, _ = _evidence(chip[None], False)
            ear = pink if side else blue
            if visible[0] and ear[0] >= 0.65 and gold[0] >= 0.35:
                yield Candidate(x, y, float(score[i, j]), True, partial=True)


@lru_cache(maxsize=2)
def _exposed_parts(right):
    # Only the outer five columns belong unambiguously to the rear badge.
    side = slice(-5, None) if right else slice(0, 5)
    masks = _parts(False)[[int(right), 2], :, side]
    return profile(False)[:, side], masks / masks.sum(axis=(1, 2), keepdims=True)


def _overlap_neighbour(image, anchor):
    """Look for an exposed ear and its own gold base on either side of a single peak."""
    patch = opponent(cv2.getRectSubPix(image, (33, 23), (anchor.x, anchor.y)))
    matches = []
    for right, strip in ((False, patch[:, :11]), (True, patch[:, -11:])):
        template, masks = _exposed_parts(right)
        scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        dx = x + 5 if right else x - 11
        # An enlarged single icon often fits the inner edge of the search strip.
        if abs(dx) < 6 or score < 0.78:
            continue
        h, w = template.shape[:2]
        delta = strip[y : y + h, x : x + w] - template
        affinity = np.exp(-np.square(delta).sum(axis=2) / (2 * 40**2))
        ear, base = np.einsum("hw,khw->k", affinity, masks)
        if ear >= 0.50 and base >= 0.35:
            matches.append(Candidate(anchor.x + dx, anchor.y + y - 4, score, True, partial=True))
    return max(matches, key=lambda p: p.similarity, default=None)
