# UI/UX acceptance

**Scan Moiré Removal 0.18.1 - Under construction ⚠️** (2026-12-31). Rules: [UI_UX_RULES.md](UI_UX_RULES.md), [SOFTWARE_RULES.md](SOFTWARE_RULES.md), [RULES.md](RULES.md).

## Control contract

All buttons are 34 px high (icon buttons 28 px), have a 2 px focus border that takes no room, react to Space, and are reached with Tab. Everything except Stop, the picture and the log buttons is disabled while work runs.

| Control | Only purpose | Side effects | Keys |
|---|---|---|---|
| Select scans / Select folder | choose what to work on | none | Ctrl+O |
| Process dropped files at once | start on dropped files without "Remove moiré" | remembered | Space |
| Folder button before a name or path | open its place, file selected | opens the file manager | Space |
| Open folder, after a run or a save | open the folder of the results, file selected if there is one | opens the file manager | Space |
| Filter / Reverse print / Report in a row of the list | open that finished file; also before it is saved | opens the program for that file type | Space |
| Folder button in a row, once saved | show the result in its folder | opens the file manager | Space |
| Double-click a row | open all finished files of that scan | the same | Enter |
| Clean it anyway | process faint or small dots; shown only then | none | Space |
| Save pattern report… | save a report of an unknown pattern; shown only then | writes the chosen zip | Space |
| Filter / Reverse print / Both | choose the mode | none | arrows |
| Removal strength, Sharpen, Reset | set the filter; put both back | none | arrows |
| Subfolder / Same folder / Picked, Change folder | choose where results go | remembered | arrows |
| Remove moiré / Stop | start or stop the work | never saves by itself | Esc stops |
| Save right away | save each result when it is ready | writes files; remembered | Space |
| Save Filter / Save Reverse print / Save all | save what is not saved yet | writes files | Space |
| Picture | compare: click moves the line, right button moves the picture, wheel zooms, double-click 100% or fit | none | arrows, Shift+arrows, + - 0 1 |
| Left and right choice on the picture | what each side shows | none | arrows |
| Folder button, Open log | open the logs folder; open the log of this or the last run | none | Space |

States of a scan in the list: Waiting, Reading… / Filter… / Reverse print…, ✓ Cleaned, – No pattern to remove, ? Unknown pattern, ✕ Failed with the reason, – Stopped. Running work shows its stage, a bar, the count and the elapsed time.

**Clicks:** drop with both check marks on: 0 clicks to saved files. Drop with one or none: 1 to 3.

## Results

**Windows:** Windows 11 Pro 10.0.29728, 3840×2160 at 100%, RTX GPU, the published one file, Python packages from `dependencies/`. **Linux:** Qt without a screen. Pictures come from `python tests/visual_check.py FOLDER` (14 states at up to three window sizes, made-up scans); they are not kept in this repository.

| Check | Result |
|---|---|
| `visual_check.py` on Windows at 100% and 125%, 0.16.2 | PASS |
| `visual_check.py` on Linux at 100% and 125% (0.16.1) and 200% (0.15.0) | PASS |
| The pictures looked at; everything fits at the default size, text whole with focus | PASS on 0.16.1, a selection of them; the window has not changed since |
| A result with lost rows put back (0.18.0) is a few rows larger: shown at its own size, not stretched | PASS on Linux, NOT RUN on Windows |
| Buttons in the list (0.18.1): both results, folder, double-click and Enter, after "Save all", after Stop, a file that is gone | PASS on Linux with simulated opening (MOCK), NOT RUN on Windows |
| `visual_check.py` with the buttons in the list at 100%, 0.18.1; pictures looked at | PASS on Linux, NOT RUN on Windows |
| Real window on Windows: open, Filter, Save, hover and focus of "Remove moiré" | PASS on 0.15.0, NOT RUN since |
| Dropping one scan and a folder, each check mark on and off (simulated drops, hidden window) | PASS |
| Nothing written while "Save right away" is off; Save all; question before unsaved results are lost | PASS, answer Save in that question NOT RUN on Windows |
| Check marks and save place after a restart | PASS |
| Esc stops, Tab reaches all controls, keys on the picture | PASS |
| New log for every run; Open log | PASS |
| Folder buttons ask for the right place | PASS; whether another file manager than Explorer selects the file: NOT RUN |
| Unreadable file in a list, log folder that cannot be written | PASS on Linux, NOT RUN on Windows |
| Drag with a real mouse, file and folder dialogs | NOT RUN |
| First installation on a PC without the packages | NOT RUN since 0.15.0 |
| Reverse print in the window on Windows | NOT RUN since 0.15.0 |

Fixed on the way: the focus border cut off button text; "Open log" was out of sight at the default size; a scan opened earlier stayed on screen beside a list.

## References

- Look: Upscayl, by the owner's wish (RULES.md). Side-by-side comparison with its current version: **NOT RUN** since 0.16.1.
- UXDT pages read again on 2026-12-29: accessibility checklist, visual accessibility, compliance checklist. Applied: contrast at least 4.5:1 (lowest: 5.1 on a button under the pointer), nothing told by colour alone, visible focus, names for all controls, usable at 200% scaling. Different on purpose: 13 px text, as DESIGN.md sets, not 16 px. A screen reader was **NOT RUN**.
