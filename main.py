#!/usr/bin/env python3
"""Entry point for the SVG / Image → G-code converter."""

from svg_gcode.gui import App


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
