"""Smoke-test: create a simple B&W test image, process it, generate G-code."""

import os
import sys
import numpy as np
from PIL import Image

# Ensure package is importable
sys.path.insert(0, os.path.dirname(__file__))

from svg_gcode.image_processor import load_and_process
from svg_gcode.gcode_generator import GCodeSettings, generate_gcode


def main():
    # 1. Create a 200x200 black image with a white rectangle in the centre
    img = np.zeros((200, 200), dtype=np.uint8)
    img[50:150, 50:150] = 255  # white square = area to carve

    test_path = os.path.join(os.path.dirname(__file__), "_test_input.png")
    Image.fromarray(img).save(test_path)
    print(f"✔ Test image saved to {test_path}")

    # 2. Load and process
    data = load_and_process(test_path, threshold=128)
    print(f"✔ Image processed: {data.src_width}×{data.src_height}, "
          f"{len(data.contours)} contour(s) found")

    for i, c in enumerate(data.contours):
        print(f"   Contour {i}: {len(c.points)} pts, hole={c.is_hole}, "
              f"children={len(c.children)}")

    # 3. Generate G-code
    settings = GCodeSettings(
        work_width=80.0,
        work_height=80.0,
        cut_depth=3.0,
        step_down=1.0,
        tool_diameter=3.175,
        step_over=0.4,
        feed_rate=600,
        plunge_rate=200,
        spindle_speed=10000,
        safe_z=5.0,
        pocket=True,
    )
    gcode = generate_gcode(data, settings)
    lines = gcode.strip().split("\n")
    print(f"✔ G-code generated: {len(lines)} lines")

    # Show first 30 lines
    print("\n--- First 30 lines of G-code ---")
    for line in lines[:30]:
        print(line)

    # 4. Save
    out_path = os.path.join(os.path.dirname(__file__), "_test_output.nc")
    with open(out_path, "w") as f:
        f.write(gcode)
    print(f"\n✔ G-code saved to {out_path}")

    # Clean up test image
    os.remove(test_path)
    print("✔ Test image cleaned up")
    print("\n🎉 All smoke tests passed!")


if __name__ == "__main__":
    main()
