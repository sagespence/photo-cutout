#!/usr/bin/env python3
"""
cutout.py

One product photo goes in. Finished website pictures come out.

WHAT IT DOES, IN ORDER
  1. Optionally crops phone screenshot bars off the photo (--screenshot), then cuts
     the subject out of its background with Apple's Vision framework.
  2. Trims the picture down to the subject, leaving a small clear margin.
  3. Works out a glow colour from the subject's own colours.
  4. Paints the glow and a contact shadow behind the subject.
  5. Saves the pictures as WebP, small enough to keep a site fast.
  6. Prints an HTML block ready to paste into a site.

Run it like this:
    python3 cutout.py photo.jpg --name "Blue Mug" --size "350 ml" --tag one-of-one

Needs macOS (the cutout uses Apple's Vision framework through mask.swift, which
is compiled the first time it runs) and Python 3 with OpenCV and Pillow:
    pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import html as html_lib
import os
import re
import subprocess
import sys
import tempfile
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------
# Settings that decide how the finished pictures look and how big they are.
# ----------------------------------------------------------------------------

SITE_BACKGROUND = (10, 10, 12)      # the near black the site sits on, as R,G,B
MAX_EDGE_PX = 1000                  # longest side of any exported picture
GRABCUT_EDGE_PX = 1100              # working size for the fallback cut, see _cut_from_saliency
SIZE_BUDGET_KB = 120                # rough ceiling per exported picture
CLEAR_MARGIN = 0.05                 # clear space left around the subject, as a fraction
SILVER_GLOW = (154, 160, 166)       # the neutral fallback glow, as R,G,B

# A subject should not fill the whole frame and should not be a speck. Anything
# outside this range means the cutout went wrong and we stop rather than
# quietly writing a bad picture.
MIN_COVERAGE = 0.05
MAX_COVERAGE = 0.92


class CutoutError(Exception):
    """Raised when the pipeline cannot produce a trustworthy result."""


def say(step: str, message: str) -> None:
    """Print one plain language progress line. Input: step label and message. Output: none."""
    print(f"  [{step}] {message}", flush=True)


def warn(message: str) -> None:
    """Print a warning that does not stop the run. Input: message text. Output: none."""
    print(f"  [!]  {message}", flush=True)


# ----------------------------------------------------------------------------
# STEP 1a. Find and remove phone screenshot bars.
# ----------------------------------------------------------------------------

def _measure_band(rows: np.ndarray, height: int) -> int:
    """
    Measure how deep a strip of phone app furniture runs, starting at one edge.

    Input: the image rows ordered from the outside edge inwards, and the full height.
    Output: the number of rows to cut away, which is zero if there is no bar.

    Four things all have to be true before a strip counts as app furniture rather
    than as an ordinary floor or table. Three of them are not enough on their own, because
    a plain smooth floor is also flat and even. The fourth is the one that
    actually decides it.
    """
    limit = min(len(rows) - 1, int(height * 0.45))
    if limit < 10:
        return 0

    strip = rows[:limit + 8].astype(np.float64)
    row_mean = strip.mean(axis=1)
    row_spread = strip.std(axis=1).mean(axis=1)

    # The bar colour is whatever the outermost row mostly is. Using the median
    # ignores anything drawn on top of it, such as a profile picture.
    band_colour = np.median(rows[0].reshape(-1, 3), axis=0)
    distance = np.abs(row_mean - band_colour).sum(axis=1)

    # Walk inwards. Allow a few odd rows, because caption text and progress lines
    # sit on top of the bar and would otherwise stop the scan at the first one.
    depth, matched = 0, 0
    for index in range(limit):
        row_matches = distance[index] < 60
        if row_matches:
            matched += 1
        share = matched / float(index + 1)
        # Only ever end the strip on a row that itself matches, otherwise the strip
        # runs on past the bar and swallows the top of the subject.
        if row_matches and share >= 0.85:
            depth = index + 1
        elif share < 0.60:
            break

    # TEST 1. The strip has to be a real slice of the picture, not a stray row or two.
    if depth < height * 0.03:
        return 0
    # TEST 2. Each row has to be flat across its width.
    if float(np.median(row_spread[:depth])) > 14.0:
        return 0
    # TEST 3. The colour has to stay put all the way down the strip. A floor drifts
    # as the light falls off across it. A bar is one colour from end to end.
    quarter = max(1, depth // 4)
    drift = np.abs(
        np.median(row_mean[:quarter], axis=0) - np.median(row_mean[depth - quarter:depth], axis=0)
    ).sum()
    if float(drift) > 24.0:
        return 0
    # TEST 4. This is the one that matters. App furniture ends in a hard line: one
    # row is bar, the next row is photo. A floor never does that, it just fades.
    # Without this test a plain even floor gets mistaken for a caption block and
    # the bottom of the subject gets cut off.
    edge = distance[depth:depth + 7]
    if edge.size == 0 or float(edge.max()) < 90.0:
        return 0
    return depth


def find_screenshot_bars(bgr: np.ndarray) -> Tuple[int, int]:
    """
    Work out how many rows of phone app furniture sit at the top and bottom.

    Input: an OpenCV BGR image.
    Output: a pair (rows to cut off the top, rows to cut off the bottom).

    This looks for the bars rather than assuming where they are, because more
    screenshots will arrive and they will not all be cropped in the same place.
    """
    height = bgr.shape[0]
    top = _measure_band(bgr, height)
    bottom = _measure_band(bgr[::-1], height)

    # Never eat more than 45 percent of the picture, whatever the scan says.
    if top + bottom > height * 0.45:
        raise CutoutError(
            "The screenshot bar detector wanted to cut away more than 45 percent of "
            "this photo. Crop the photo by hand and try again."
        )
    return top, bottom


# ----------------------------------------------------------------------------
# STEP 1b. Cut the subject out of its background.
# ----------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
MASK_HELPER = os.path.join(HERE, "mask")
MASK_SOURCE = os.path.join(HERE, "mask.swift")


def _ensure_mask_helper() -> None:
    """
    Compile mask.swift into ./mask the first time it is needed.

    Input: none. Output: none. Raises CutoutError if it cannot be built.
    """
    if os.path.isfile(MASK_HELPER):
        return
    if sys.platform != "darwin":
        raise CutoutError("The cutout step uses Apple's Vision framework, so it only runs on macOS.")
    say("setup", "Building the Apple Vision helper (first run only).")
    build = subprocess.run(["swiftc", "-O", MASK_SOURCE, "-o", MASK_HELPER],
                           capture_output=True, text=True)
    if build.returncode != 0 or not os.path.isfile(MASK_HELPER):
        raise CutoutError("Could not build the cutout helper. Install the Xcode command line "
                          "tools (xcode-select --install) and run: swiftc -O mask.swift -o mask\n"
                          + build.stderr.strip())


def _run_mask_helper(bgr: np.ndarray) -> Tuple[Optional[np.ndarray], int, str]:
    """
    Run the Apple Vision helper on one image.

    Input: an OpenCV BGR image.
    Output: (grey mask the same size, helper exit code, the helper's error text).
    Exit 0 = subject mask, 3 = no clear subject so the mask is a saliency heat map,
    anything else = failure (mask is None).
    """
    with tempfile.TemporaryDirectory() as tmp:
        photo_path = os.path.join(tmp, "in.png")
        mask_path = os.path.join(tmp, "mask.png")
        cv2.imwrite(photo_path, bgr)
        run = subprocess.run([MASK_HELPER, photo_path, mask_path], capture_output=True, text=True)
        if run.returncode not in (0, 3):
            return None, run.returncode, run.stderr.strip()
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape[:2] != bgr.shape[:2]:
        raise CutoutError("The cutout helper returned a mask that does not match the photo.")
    return mask, run.returncode, ""


def _second_pass_on_crop(bgr: np.ndarray, first: np.ndarray, margin: float = 0.08) -> np.ndarray:
    """
    Run Vision again on a tight crop around the first result and paste it back.

    Input: the photo and the first-pass mask. Output: a mask the same size as the photo.

    WHY: Vision works at a fixed internal size, so a subject that is small in the frame
    gets few pixels. On the bicycle test photo the first pass lost the handlebars, the
    top tube and the seat; the pass on the crop got all three back. Measured 2026-11-28.
    """
    ys, xs = np.where(first > 127)
    if ys.size == 0:
        return first
    height, width = first.shape[:2]
    pad_y = int((ys.max() - ys.min()) * margin)
    pad_x = int((xs.max() - xs.min()) * margin)
    y0, y1 = max(0, ys.min() - pad_y), min(height, ys.max() + pad_y + 1)
    x0, x1 = max(0, xs.min() - pad_x), min(width, xs.max() + pad_x + 1)
    crop_mask, code, _ = _run_mask_helper(bgr[y0:y1, x0:x1])
    if crop_mask is None or code != 0:
        return first
    second = np.zeros_like(first)
    second[y0:y1, x0:x1] = crop_mask
    return second


def _tighten_edge(mask: np.ndarray) -> np.ndarray:
    """
    Pull the edge in by about a pixel per 800 and soften it slightly.

    Input: a grey mask. Output: the tightened mask.
    WHY: Vision's edge sits a little outside the subject, so a rim of background colour
    came along (a green line round the cat from the grass behind it).
    """
    shrink = max(1, int(round(max(mask.shape[:2]) / 800.0)))
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=shrink)
    return cv2.GaussianBlur(mask, (3, 3), 0)


def _cut_from_saliency(bgr: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """
    Fallback cut for a photo where Vision finds no single subject.

    Input: the photo and Apple's attention heat map. Output: a mask the same size.
    The hottest part of the map is taken as certain subject, the warm part as maybe,
    and a colour-based cut (GrabCut) decides the rest. Keeps the biggest piece only.
    """
    full_h, full_w = heat.shape[:2]
    scale = min(1.0, GRABCUT_EDGE_PX / float(max(full_h, full_w)))
    small = cv2.resize(bgr, (int(full_w * scale), int(full_h * scale)), interpolation=cv2.INTER_AREA)
    small_heat = cv2.resize(heat, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    peak = float(small_heat.max())
    if peak < 30:
        raise CutoutError("The cutout step found no subject in this photo. Check you sent the right file.")
    seed = np.full(small_heat.shape, cv2.GC_PR_BGD, np.uint8)
    seed[small_heat > 0.2 * peak] = cv2.GC_PR_FGD
    seed[small_heat > 0.6 * peak] = cv2.GC_FGD
    cv2.setRNGSeed(1234)
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, seed, None, background_model, foreground_model, 6, cv2.GC_INIT_WITH_MASK)
    keep = np.where((seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep, 8)
    if count > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = np.where(labels == biggest, 255, 0).astype(np.uint8)
    keep = cv2.resize(keep, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
    return np.where(keep > 127, 255, 0).astype(np.uint8)


def cut_out_subject(bgr: np.ndarray) -> np.ndarray:
    """
    Cut the subject out with Apple's Vision subject mask (mask.swift, compiled to ./mask).

    Input: an OpenCV BGR image that already has any screenshot bars removed.
    Output: a single channel mask the same size as the image, 0 background, 255 subject.

    WHY THIS REPLACED GRABCUT: GrabCut left background showing in holes (the table
    inside a mug handle) and attached cast shadows to the subject. The Apple Vision
    subject mask did neither. Measured 2026-11-28 on mug.jpg.
    Steps: first pass on the whole photo, second pass on a crop around the subject,
    then the edge is pulled in. If Vision finds no subject, Apple's attention map
    seeds a colour-based cut instead and a warning is printed.
    """
    _ensure_mask_helper()
    first, code, helper_error = _run_mask_helper(bgr)
    if first is None:
        raise CutoutError("The cutout step failed on this photo. Apple Vision said: "
                          + (helper_error or f"nothing (exit code {code})"))
    if code == 3:
        warn("No single clear subject in this photo, so the cut is a best guess from where "
             "the eye goes. Look at it before you use it.")
        return _cut_from_saliency(bgr, first)
    return _tighten_edge(_second_pass_on_crop(bgr, first))


def check_cutout(bgr: np.ndarray, mask: np.ndarray) -> None:
    """
    Refuse to continue if the cutout looks wrong. Input: image and mask. Output: none.

    Raises CutoutError on a clearly bad result and prints a warning on a doubtful one.
    A silently bad cutout is worse than a loud failure, because a bad one gets
    published.
    """
    height, width = mask.shape[:2]
    solid = mask > 127
    coverage = float(solid.mean())

    if coverage < MIN_COVERAGE:
        raise CutoutError(
            f"The cutout only found {coverage:.0%} of the photo. That is too small to "
            "be the subject. Try a photo where the subject is bigger in the frame."
        )
    if coverage > MAX_COVERAGE:
        raise CutoutError(
            f"The cutout claimed {coverage:.0%} of the photo, so it has grabbed the "
            "background as well as the subject. Take the photo again with more space "
            "around all four sides of the subject."
        )

    # A near perfect rectangle usually means the cut found the edge of the photo.
    # It can also be a real box or a framed print, so this warns instead of stopping.
    contours, _ = cv2.findContours(
        (solid * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    outline = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(outline))
    x, y, w, h = cv2.boundingRect(outline)
    if hull_area > 0 and (w * h) > 0 and hull_area / float(w * h) > 0.985:
        warn("The cutout came out as a plain rectangle. That is right for a box or a framed "
             "print. For anything else it found the edge of the photo, so look at it first.")


# ----------------------------------------------------------------------------
# STEP 2. Trim to the subject with a small clear margin.
# ----------------------------------------------------------------------------

def trim_to_subject(bgr: np.ndarray, mask: np.ndarray, margin: float = CLEAR_MARGIN) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop image and mask down to the subject plus a little clear space.

    Input: image, mask, and the margin as a fraction of the subject's size.
    Output: the cropped image and the cropped mask.
    """
    rows, cols = np.where(mask > 10)
    if rows.size == 0:
        raise CutoutError("The cutout is empty, so there is nothing to trim to.")
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(cols.min()), int(cols.max())

    pad = int(round(max(bottom - top, right - left) * margin))
    top = max(0, top - pad)
    left = max(0, left - pad)
    bottom = min(mask.shape[0] - 1, bottom + pad)
    right = min(mask.shape[1] - 1, right + pad)

    cropped_mask = mask[top:bottom + 1, left:right + 1]
    cropped_image = bgr[top:bottom + 1, left:right + 1]

    if min(cropped_mask.shape[:2]) < 200:
        raise CutoutError(
            "The subject came out under 200 pixels across, which is too small for a site. "
            "Send a bigger photo."
        )
    return cropped_image, cropped_mask


# ----------------------------------------------------------------------------
# STEP 3. Choose the glow colour.
# ----------------------------------------------------------------------------

def hue_name(hue_opencv: int) -> str:
    """Turn an OpenCV hue value into an everyday colour word. Input: hue 0 to 179. Output: a word."""
    degrees = hue_opencv * 2
    bands = [
        (15, "red"), (45, "orange"), (70, "yellow"), (160, "green"),
        (195, "teal"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red"),
    ]
    for limit, name in bands:
        if degrees < limit:
            return name
    return "red"


def pick_glow_colour(bgr: np.ndarray, mask: np.ndarray) -> Tuple[Tuple[int, int, int], str, str]:
    """
    Choose the colour of the haze that sits behind the subject.

    Input: the cropped image and its mask.
    Output: an R,G,B triple, the branch name, and a plain language explanation.

    TWO THINGS THIS DELIBERATELY AVOIDS.
    First, it does not average the whole subject. Plenty of products carry dark
    outlines, dark detail or deep shadow. Averaging pulls all of that in and the
    result comes out as washed out mud with no life in it.
    So only vivid pixels are counted, meaning strongly coloured ones that are
    neither nearly black nor blown out white.

    Second, it does not force a colour onto a subject that has none. An earlier
    version averaged a black and white piece and produced a blue glow, because
    the tiny colour noise left in a grey photo leans slightly blue. There was no
    blue anywhere in that piece. So if barely any vivid pixels exist, the piece is
    treated as monochrome and gets a neutral silver haze instead of an invented hue.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Look only well inside the subject, so its outline is not counted.
    inside = cv2.erode(
        (mask > 127).astype(np.uint8) * 255,
        np.ones((5, 5), np.uint8),
        iterations=max(2, int(min(mask.shape[:2]) * 0.01)),
    ) > 0
    if inside.sum() < 500:
        inside = mask > 127

    vivid = inside & (saturation >= 90) & (value >= 60) & (value <= 245)
    vivid_share = float(vivid.sum()) / float(max(1, inside.sum()))

    if vivid_share < 0.02:
        note = (
            f"only {vivid_share:.1%} of this subject is strongly coloured, so it counts as "
            "black and white. Using a neutral silver haze rather than inventing a colour."
        )
        return SILVER_GLOW, "monochrome", note

    # Several colours may be present. Take the one that dominates rather than the
    # average, because averaging a red piece with a blue detail gives grey.
    histogram = np.bincount(
        hue[vivid].astype(np.int64), weights=saturation[vivid].astype(np.float64), minlength=180
    )
    smoothed = np.convolve(np.concatenate([histogram] * 3), np.ones(9) / 9.0, mode="same")[180:360]
    peak = int(np.argmax(smoothed))

    gap = np.abs(hue.astype(np.int16) - peak)
    gap = np.minimum(gap, 180 - gap)
    chosen = vivid & (gap <= 8)
    if chosen.sum() < 200:
        chosen = vivid

    mean_bgr = bgr[chosen].reshape(-1, 3).mean(axis=0)

    # Lift it a little so it reads as light rather than as paint.
    lifted = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0][0].astype(np.float64)
    lifted[1] = min(255.0, lifted[1] * 1.30)
    lifted[2] = float(np.clip(lifted[2] * 1.15, 120.0, 235.0))
    final_bgr = cv2.cvtColor(np.uint8([[lifted]]), cv2.COLOR_HSV2BGR)[0][0]
    rgb = (int(final_bgr[2]), int(final_bgr[1]), int(final_bgr[0]))

    note = (
        f"{vivid_share:.0%} of this subject is strongly coloured and the main colour is "
        f"{hue_name(peak)}. Using that."
    )
    return rgb, "colour", note


# ----------------------------------------------------------------------------
# STEP 4. Paint the glow and the contact shadow.
# ----------------------------------------------------------------------------

def render_scene(bgr: np.ndarray, mask: np.ndarray, glow_rgb: Tuple[int, int, int]) -> Image.Image:
    """
    Build the finished picture: haze, then contact shadow, then the subject on top.

    Input: cropped image, cropped mask, and the glow colour as R,G,B.
    Output: a Pillow RGB image on the near black page background.
    """
    height, width = mask.shape[:2]
    pad = int(max(height, width) * 0.26)
    canvas_h, canvas_w = height + pad * 2, width + pad * 2

    scene = np.zeros((canvas_h, canvas_w, 3), np.float64)
    scene[:, :] = SITE_BACKGROUND[::-1]  # stored as BGR

    placed_mask = np.zeros((canvas_h, canvas_w), np.float64)
    placed_mask[pad:pad + height, pad:pad + width] = mask.astype(np.float64) / 255.0

    # The haze. Blur the subject's own shape a long way out, so the light looks like
    # it is coming off the subject rather than sitting behind it as a disc.
    blur = int(max(canvas_h, canvas_w) * 0.12) | 1
    haze = cv2.GaussianBlur(placed_mask, (blur, blur), 0)
    haze = cv2.GaussianBlur(haze, (blur, blur), 0)
    haze = np.clip(haze / max(haze.max(), 1e-6), 0, 1) ** 0.78
    haze *= 0.60
    glow_bgr = np.array(glow_rgb[::-1], np.float64)
    scene += haze[:, :, None] * (glow_bgr - scene)

    # The contact shadow. Take the lower slice of the subject, squash it flat, blur it,
    # and sit it just under the subject so the piece looks like it is resting on something.
    lower = placed_mask.copy()
    cut = pad + int(height * 0.72)
    lower[:cut, :] = 0
    shadow = cv2.resize(lower, (canvas_w, max(8, int(canvas_h * 0.10))))
    plate = np.zeros((canvas_h, canvas_w), np.float64)
    top = pad + height - int(shadow.shape[0] * 0.45)
    top = min(top, canvas_h - shadow.shape[0])
    plate[top:top + shadow.shape[0], :] = shadow
    shadow_blur = int(max(canvas_h, canvas_w) * 0.035) | 1
    plate = cv2.GaussianBlur(plate, (shadow_blur, shadow_blur), 0)
    plate = np.clip(plate / max(plate.max(), 1e-6), 0, 1) * 0.62
    scene *= (1.0 - plate[:, :, None] * 0.9)

    # The subject itself, sitting on top of everything.
    subject = np.zeros((canvas_h, canvas_w, 3), np.float64)
    subject[pad:pad + height, pad:pad + width] = bgr.astype(np.float64)
    alpha = placed_mask[:, :, None]
    scene = scene * (1 - alpha) + subject * alpha

    scene = np.clip(scene, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB))


def build_transparent_cutout(bgr: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Make the subject on a see through background. Input: image and mask. Output: a Pillow RGBA image."""
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask
    return Image.fromarray(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA))


# ----------------------------------------------------------------------------
# STEP 5. Save as WebP inside the size budget.
# ----------------------------------------------------------------------------

def save_webp(image: Image.Image, path: str, budget_kb: int = SIZE_BUDGET_KB) -> int:
    """
    Save a picture as WebP, shrinking quality then size until it fits the budget.

    Input: a Pillow image, an output path, and a size ceiling in kilobytes.
    Output: the final file size in kilobytes.
    """
    working = image.copy()
    working.thumbnail((MAX_EDGE_PX, MAX_EDGE_PX), Image.LANCZOS)

    for attempt in range(6):
        for quality in (86, 78, 70, 62, 55):
            working.save(path, "WEBP", quality=quality, method=6)
            size_kb = os.path.getsize(path) / 1024.0
            if size_kb <= budget_kb:
                return int(round(size_kb))
        # Still too heavy, so make the picture itself smaller and try again.
        working = working.resize(
            (int(working.width * 0.85), int(working.height * 0.85)), Image.LANCZOS
        )
    return int(round(os.path.getsize(path) / 1024.0))


# ----------------------------------------------------------------------------
# STEP 6. Write the HTML block.
# ----------------------------------------------------------------------------

HTML_TEMPLATE = """<!-- Paste this block in with your other items. -->
<!-- Replace the name and the size if they are not right. -->
<article class="item" style="--glow: {glow_hex};">
  <div class="item-stage">
    <img src="images/{slug}.webp" alt="{name}" width="{width}" height="{height}" loading="lazy">
  </div>
  <h3 class="item-name">{name}</h3>
  <p class="item-size">{size}</p>
  <p class="item-tag item-tag--{tag_class}">{tag_label}</p>
</article>

<!--
  ONE TIME ONLY. If the site does not already have these rules, paste them into
  the stylesheet once. Every item after that only needs the block above.

  .item-stage {{
    position: relative;
    display: flex;
    justify-content: center;
    background: #0a0a0c;
  }}
  .item-stage::before {{
    content: "";
    position: absolute;
    inset: 8%;
    border-radius: 50%;
    background: radial-gradient(closest-side, var(--glow), transparent 70%);
    opacity: .55;
    filter: blur(38px);
  }}
  .item-stage img {{
    position: relative;
    width: 100%;
    height: auto;
    filter: drop-shadow(0 26px 22px rgba(0,0,0,.62));
  }}
-->
"""


def build_html(slug: str, name: str, size: str, tag: str, glow_rgb: Tuple[int, int, int],
               width: int, height: int) -> str:
    """Fill in the HTML block. Input: the item's details. Output: the block as text."""
    labels = {"one-of-one": ("One of one", "one-of-one"),
              "available": ("Available to order", "available")}
    label, css_class = labels[tag]
    return HTML_TEMPLATE.format(
        glow_hex="#{:02X}{:02X}{:02X}".format(*glow_rgb),
        slug=slug, name=html_lib.escape(name), size=html_lib.escape(size),
        tag_label=label, tag_class=css_class,
        width=width, height=height,
    )


# ----------------------------------------------------------------------------
# Putting it together.
# ----------------------------------------------------------------------------

def slugify(text: str, fallback: str = "item") -> str:
    """
    Turn an item name into a safe file name.

    Input: any text, and a fallback for when nothing usable is left (for example a name
    written only in non-Latin letters). Output: lowercase letters and digits with hyphens.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if slug:
        return slug
    return re.sub(r"[^a-z0-9]+", "-", fallback.lower()).strip("-") or "item"


def process(photo: str, name: str, size: str, tag: str, out_dir: str, screenshot: bool = False) -> None:
    """
    Run all six steps on one photo. Input: photo path and item details. Output: none.

    Writes two WebP pictures and one HTML file into out_dir and prints what it did.
    """
    if not os.path.isfile(photo):
        raise CutoutError(f"There is no file at {photo}. Check the name and the folder.")

    bgr = cv2.imread(photo)
    if bgr is None:
        raise CutoutError(
            f"{photo} could not be opened as a picture. If it is a HEIC file from an "
            "iPhone, export it as JPEG first."
        )
    os.makedirs(out_dir, exist_ok=True)
    slug = slugify(name, fallback=os.path.splitext(os.path.basename(photo))[0])

    print(f"\nWorking on: {name}")
    print(f"Photo: {photo}  ({bgr.shape[1]} by {bgr.shape[0]} pixels)\n")

    # Step 1a. Bar cropping is opt-in (--screenshot): on ordinary photos it wrongly trimmed rows.
    if screenshot:
        top, bottom = find_screenshot_bars(bgr)
        if top or bottom:
            bgr = bgr[top:bgr.shape[0] - bottom]
            say("1 of 6", f"This looked like a phone screenshot, so I cut {top} pixels off the "
                          f"top and {bottom} off the bottom before doing anything else.")
        else:
            say("1 of 6", "No phone screenshot bars found, so I used the photo as it is.")
    else:
        say("1 of 6", "Not a screenshot (no --screenshot flag), so I used the photo as it is.")

    # Step 1b
    mask = cut_out_subject(bgr)
    check_cutout(bgr, mask)
    coverage = float((mask > 127).mean())
    say("1 of 6", f"Cut the subject away from the background. It fills {coverage:.0%} of the photo.")

    # Step 2
    bgr, mask = trim_to_subject(bgr, mask)
    say("2 of 6", f"Trimmed down to the subject itself, now {mask.shape[1]} by {mask.shape[0]} "
                  "pixels with a small clear margin around it.")

    # Step 3
    glow_rgb, branch, note = pick_glow_colour(bgr, mask)
    glow_hex = "#{:02X}{:02X}{:02X}".format(*glow_rgb)
    if branch == "monochrome":
        say("3 of 6", f"Glow colour: SILVER, because {note} The colour is {glow_hex}.")
    else:
        say("3 of 6", f"Glow colour: FROM THE SUBJECT, because {note} The colour is {glow_hex}.")

    # Step 4
    scene = render_scene(bgr, mask, glow_rgb)
    cutout = build_transparent_cutout(bgr, mask)
    say("4 of 6", "Painted the glow and the contact shadow behind the subject.")

    # Step 5
    cutout_path = os.path.join(out_dir, f"{slug}.webp")
    scene_path = os.path.join(out_dir, f"{slug}-preview.webp")
    cutout_kb = save_webp(cutout, cutout_path)
    scene_kb = save_webp(scene, scene_path)
    final = Image.open(cutout_path)
    say("5 of 6", f"Saved {slug}.webp at {cutout_kb} KB. This is the see-through cutout for the site.")
    say("5 of 6", f"Saved {slug}-preview.webp at {scene_kb} KB. This is just so you can "
                  "see how it will look.")
    if cutout_kb > SIZE_BUDGET_KB:
        warn(f"{slug}.webp came out at {cutout_kb} KB, over the {SIZE_BUDGET_KB} KB target. "
             "The site will still work but it will be a little heavier.")

    # Step 6
    html = build_html(slug, name, size, tag, glow_rgb, final.width, final.height)
    html_path = os.path.join(out_dir, f"{slug}.html")
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write(html)
    say("6 of 6", f"Wrote the HTML block to {slug}.html.")

    print(f"\nDone. Everything is in: {os.path.abspath(out_dir)}")
    print(f"Copy {slug}.webp into your site's images folder, then paste the HTML block in.\n")
    print("-" * 68)
    print(html)
    print("-" * 68)


def main() -> int:
    """Read the command line and run the pipeline. Input: none. Output: an exit code."""
    parser = argparse.ArgumentParser(
        description="Turn one product photo into finished website pictures.",
        epilog='Example: python3 cutout.py photo.jpg --name "Blue Mug" --size "350 ml" --tag one-of-one',
    )
    parser.add_argument("photo", help="The photo to cut out.")
    parser.add_argument("--name", help="The item's name. Defaults to the photo's file name.")
    parser.add_argument("--size", default="Size to be confirmed", help='For example "80 x 75 cm".')
    parser.add_argument("--tag", default="available", choices=["one-of-one", "available"],
                        help="Whether this piece is one of one or available to order.")
    parser.add_argument("--screenshot", action="store_true",
                        help="The photo is a phone screenshot: crop the app bars off first.")
    parser.add_argument("--out", default="output", help="Where to put the finished files.")
    args = parser.parse_args()
    if not args.name:
        args.name = os.path.splitext(os.path.basename(args.photo))[0]

    try:
        process(args.photo, args.name, args.size, args.tag, args.out, args.screenshot)
    except CutoutError as problem:
        print("\nSTOPPED. This photo did not work.\n", file=sys.stderr)
        print(f"  {problem}\n", file=sys.stderr)
        print("Nothing was saved. Fix the photo and run it again.\n", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
