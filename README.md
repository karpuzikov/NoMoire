# Scan Moiré Removal

**Version: 0.17.0 - Under construction ⚠️**

Download [Scan Moire Removal v0.17.00.pyw](https://raw.githubusercontent.com/karpuzikov/NoMoire/main/Scan%20Moire%20Removal%20v0.17.00.pyw) and double-click it. Windows, Python 3.11 or newer.

Finds out which moiré pattern a scan has, then applies the descreen made for that pattern to the whole picture.

1. **Detect.** The page is searched for repeating patterns that return across it.
2. **Classify.** The pattern gets one of the types below.
3. **Descreen.** That type's algorithm builds one fixed filter, which is applied from the first pixel to the last, exactly the same at every pixel: no masks, protected areas or steps that adapt to what is pictured. Narrow cuts are only as deep as they help the page as a whole, so that they draw no lines beside letters. Where the dots of two or three inks overlap they make a coarser pattern, strongest in dark places. It is calculated from the ink dots with one formula for the whole page and subtracted first. Differences in colour are cut at a lower frequency than brightness, which removes coloured grain and keeps edges sharp.

**Modes.** *Filter* works as described in step 3 and takes seconds, on the graphics card if there is a suitable NVIDIA one, otherwise on all processor cores. *Reverse print* runs the printing process backwards: it finds each ink's dot grid, then looks for the picture whose simulated print and scan matches yours. One model with the same settings covers the whole picture, but the result at a pixel depends on the dots around it, so it is not one fixed filter. Overall colours are held to those of the filter, and any trace of the dots that is left is calculated and subtracted in the same way. Last, the grain that uneven dots leave is measured in the plain places of the page and lowered with one table for the whole page; a little under half stays, so that the picture looks natural. Fine paper-like texture that looks the same as grain is lowered with it. Patterns without print dots, such as scanner stripes, always get the filter.

**Optional AI modes.** *AI Bendel* and *AI ColorDS* use free models that were trained to remove print dots. To use one, press it under “AI model (optional)” in Step 2; press Filter to go back. They are off unless you choose one, and a model is downloaded (24 and 67 MB) only when its mode is used for the first time. They run on this computer; scans are never sent anywhere. The whole picture goes through the model with the same settings, the size of the scan stays, and overall colours are held to those of the scan. ColorDS wipes out coloured letters that are as bright as their background, so only brightness is taken from it and colour comes from the filter. But a model reacts to what is pictured, so unlike the filter it may smooth away or invent fine detail. An NVIDIA graphics card is strongly recommended. Removal strength and Sharpen have no effect on them.

| Mode | Model, unchanged | Licence |
|---|---|---|
| AI Bendel | [1x-Bendel-Halftone](https://openmodeldb.info/models/1x-Bendel-Halftone) by Bendel | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AI ColorDS | [4x-WTP-ColorDS](https://openmodeldb.info/models/4x-WTP-ColorDS) by umzi.x.dead | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

| Type | How it is recognised | What is applied |
|---|---|---|
| One-ink halftone | one square dot grid | smooth cosine cut ending just below the dot frequency; coarser detail stays |
| Multi-ink halftone (rosette) | several dot grids at different angles | the same cut, plus narrow filters where inks mix, at yellow dots coarser than the rest, and where dots jump at scanner seams |
| Halftone near the resolution limit | dots under 2.9 pixels, strong; folded colour bands | the same; the bands are found in the averaged page spectrum |
| Softened halftone | dots under 2.9 pixels, faint after resizing or compression | the same, at the softened dots' own frequency |
| Line pattern | lines in one direction, such as scanner stripes | narrow filters at the lines' own frequency |
| Coarse moiré bands | square pattern wider than a print dot | narrow filters at the bands |
| Random-dot (stochastic) screen | fine texture without a grid | smooth cut of all fine texture |

**Not processed, no file written:** scans with no moiré, with dots too faint to see, with dots only in small spots such as a logo (tick "Clean it anyway" to clean those), and with an unknown pattern.

**Unknown pattern:** the program says so and offers "Save pattern report…". Runs over several scans and command-line runs save `NAME_moire-report.zip` by themselves. Send that file to Claude to have the pattern added. It holds sample crops, their spectra, a small overview and the measurements.

**Start:** the whole program is in that one file, which can be anywhere. The first start installs what it needs, including PyTorch (a large download) for Reverse print and the AI modes. Everything of its own is in `Documents/Karpuzikov Tools/Scan Moire Removal`: packages in `dependencies`, AI models in `models`, one log for each run in `logs`, and `settings.ini`.

**Window:** select or drop scans, choose Filter (the default), Reverse print, both or an AI mode, and press "Remove moiré". With one scan, you choose above the picture what is on each side of the line: the original or any result. The line goes where you click. Drag with the right button to move the picture, turn the wheel to zoom, double-click for 100%. Keys: arrows move the line, Shift and arrows the picture, `+` and `-` zoom, `0` fits, `1` is 100%, Esc stops. With several scans, a list shows the state of each. The folder button before a file or folder opens its place, and “Open log” opens the log of the last run.

**Drag and drop:** one scan, several scans, one folder, several folders, or a mix of them, on the window or on the program file. One scan opens for comparing; more are cleaned one after the other. Only the scans directly in a folder are used, not those in its subfolders. With "Process dropped files at once" ticked, everything you drop is cleaned without pressing "Remove moiré".

**Where results go:** into a `clean` subfolder beside each scan, into the same folder as the scan, or into one folder that you pick. If scans from different folders have the same name, a picked folder gets a subfolder for each, so that none replaces another. With “Save right away” ticked, every result is saved as soon as it is ready. Without it nothing is saved until you press a button of Step 4. The choices are remembered.

**File names:** `_clean_filter` is added for the Filter mode, `_clean_reverse` for Reverse print, `_clean_ai_bendel` and `_clean_ai_colords` for the AI modes.

**Command line:** `python "Scan Moire Removal v0.17.00.pyw" scan.jpg` or `python "Scan Moire Removal v0.17.00.pyw" FOLDER -o OUTPUT`. Add `--reverse` for the Reverse print mode, or `--ai bendel` or `--ai colords` for an AI mode. Originals are never overwritten.

**Tests:** `pip install pytest`, then `python -m pytest`. `python tests/visual_check.py FOLDER` takes and checks screenshots of every state of the window. **Build the one file:** `python build.py`.

**Before changing anything:** read [CONTINUITY.md](CONTINUITY.md), [RULES.md](RULES.md), [SOFTWARE_RULES.md](SOFTWARE_RULES.md) and [UI_UX_RULES.md](UI_UX_RULES.md).

**Adding a type:** recognise it in `descreen/patterns.py`, add its algorithm to `ALGORITHMS` in `descreen/engine.py`, and add an example to the tests.

Limits: scan at 600 dpi when you can. Scans above 600 dpi are also searched in reduced copies, so large dots are found; the descreen always runs on the full-size scan. 48-bit colour files are read as 24-bit. The filter runs on the processor when there is no NVIDIA card or its memory is full. Reverse print uses an NVIDIA graphics card if there is one; without it a page can take half an hour. It works on colour and grey scans, not on CMYK files.
