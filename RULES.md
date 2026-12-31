# Project rules

These add to [SOFTWARE_RULES.md](SOFTWARE_RULES.md) and [UI_UX_RULES.md](UI_UX_RULES.md) and never weaken them.

## Processing

1. **Whole picture only.** No partial moiré removal: the picture is processed from the first pixel to the last.
2. **Even.** No preferential treatment for any part of the picture. The Filter mode uses one fixed calculation for the page: no masks, protected areas, clamps, bilateral or tile-adaptive steps. Text gets the same processing as everything else.
3. **Full hardware.** Use the graphics card and all processor cores to finish as fast as possible. The result must not depend on which one is used (at most 1 of 255 tones apart).
4. **Detect, classify, then process.** Each pattern type has its own algorithm. Scans without a pattern, and scans whose pattern is unknown, are left alone and no file is written. The user is told about an unknown pattern, so that it can be added.
5. **No blur, no colour change.** Overall colours stay as they are in the scan. A cleaner result that costs sharpness is not accepted.
6. **No automatic settings** that change the look without being asked for. Unknown scanners made most of the scans.
7. **No added patterns.** Compare every change with the version before it on real scans: dark areas, gradients, hair and the places beside letters first.
8. **Originals are never changed.** Results go to a `clean` subfolder, the same folder or a picked one, with `_clean_filter`, `_clean_reverse` or `_clean_ai_…` added.
9. **Reverse print** runs the printing process backwards. It is a mode of its own beside Filter, not one fixed filter. Never clear the grain out completely, or the result looks like a heavily compressed JPEG.
10. **AI modes are optional.** Never preselected, never part of another mode, and nothing is downloaded or loaded before one is started. They react to content, so rule 2 cannot hold for the model itself; everything around it (reducing, colours) is one calculation for the page. Scans stay on the computer. Only model files with the pinned checksum are used.

## Window

- Filter is preselected. Reverse print and both together stay available for comparing.
- The line between before and after moves to where the picture is clicked.
- Any mix of scans and folders can be dropped. One check mark processes them at once, another one saves results right away. They are independent: processing never saves by itself.
- **Look:** the named reference is [Upscayl](https://github.com/upscayl/upscayl): steps in a panel on the left, the picture on the right, its slate and indigo colours. By UI_UX_RULES.md a named reference comes before the palette of DESIGN.md. Upscayl is AGPL: the look is redrawn, no code or images are copied.
- A file or folder is named only through `PathText`, which puts the open-folder button before it. A test fails if a path is shown in any other way.

## Repository

- The root holds only the current `Scan Moire Removal vX.YY.ZZ.pyw`, made by `python build.py`. A test fails if it differs from the source.
- This repository is public. No scans, results, logs, reports or personal details in it; tests use made-up scans.
