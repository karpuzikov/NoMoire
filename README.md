# Scan Moiré Removal

**Version: 0.19.0 - Under construction ⚠️**

This app removes scan moiré from pictures.

Printed pictures are made of tiny dots. Scanning them often leaves those dots, or wavy patterns and stripes, all over the image.

**How it works:** the app scans the picture to detect the halftone pattern, then applies the matching filter to the whole picture. Your original file is never changed.

## How to use it

1. **[Download](https://github.com/karpuzikov/NoMoire/releases/latest)** the `.pyw` file and double-click it. You need Windows and Python 3.11 or newer. The first start downloads the rest.
2. **Select scans** or **Select folder**, or drop them on the window.
3. Click **Remove moiré**. The default **Filter** mode takes seconds. **Reverse print** is a slower alternative that works the printing process backwards.
4. Click **Save**. By default the cleaned copy goes into a `clean` folder beside your scan.
