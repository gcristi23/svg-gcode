# SVG/Image to G-code Converter

A desktop application that converts black-and-white SVG or raster images into
G-code suitable for CNC carving.  The **white** regions of the image are
carved out to a user-specified depth.

## Features

- Load **SVG**, **PNG**, **JPG**, **BMP**, or **TIFF** images
- Automatic black/white thresholding with adjustable level
- Contour-based toolpath generation (carves white areas)
- Configurable output dimensions (width × height in mm)
- Configurable cutting depth, step-down, feed rate, plunge rate, and safe-Z
- Selectable tool diameter for offset/pocket clearing
- G-code preview in the GUI (toolpath visualisation)
- Export G-code to `.nc` / `.gcode` file

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The GUI will open.  Load an image, adjust parameters, click **Generate G-code**,
preview the result, and **Save** the G-code file.

## Project structure

```
svg-gcode/
├── main.py                  # Entry point
├── requirements.txt
├── README.md
└── svg_gcode/
    ├── __init__.py
    ├── image_processor.py   # Image/SVG loading & contour detection
    ├── gcode_generator.py   # Toolpath & G-code generation
    └── gui.py               # Tkinter GUI
```
