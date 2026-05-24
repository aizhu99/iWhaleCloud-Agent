from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

from skills.base import BaseSkillHandler, DryRunResult, SkillError, SkillExecutionResult


FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "11110", "10001", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "11110", "10000", "10000", "10000", "11111"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "K": ("10001", "10010", "11100", "10010", "10001", "10001", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
}


class Handler(BaseSkillHandler):
    def dry_run(self, args: dict[str, Any], manifest: dict[str, Any]) -> DryRunResult:
        pixel_count = args["width"] * args["height"]
        estimated_size_kb = max(24, math.ceil(pixel_count / 22000))
        return DryRunResult(
            success=True,
            normalized_args=args,
            estimated_cost={
                "estimated_tokens": max(48, math.ceil(len(args["title"] + args.get("subtitle", "")) / 4)),
                "estimated_duration_ms": min(700, 150 + pixel_count // 6000),
                "estimated_file_size_kb": estimated_size_kb,
            },
        )

    def execute(self, args: dict[str, Any], manifest: dict[str, Any], output_path: Path) -> SkillExecutionResult:
        self.execution_count += 1
        try:
            width = args["width"]
            height = args["height"]
            pixels = bytearray(width * height * 3)
            self._fill_background(pixels, width, height, args["style"])
            self._draw_frame(pixels, width, height)
            self._draw_text(pixels, width, height, args["title"], 60, max(60, height // 5), scale=max(3, width // 240))
            if args.get("subtitle"):
                self._draw_text(
                    pixels,
                    width,
                    height,
                    args["subtitle"],
                    60,
                    max(140, height // 2),
                    scale=max(2, width // 360),
                    color=(220, 235, 248),
                )
            output_path.write_bytes(self._encode_png(width, height, pixels))
            return SkillExecutionResult(
                success=True,
                artifact_path=str(output_path),
                artifact_type=manifest["artifact_type"],
                mime=manifest["mime"],
                meta={
                    "title": args["title"],
                    "subtitle": args.get("subtitle", ""),
                    "style": args["style"],
                    "width": width,
                    "height": height,
                    "format": "PNG",
                },
                metrics={"pixels": width * height},
            )
        except Exception as exc:
            return SkillExecutionResult(
                success=False,
                error=SkillError(code="image_render_failed", message=str(exc), retryable=True),
            )

    def _fill_background(self, pixels: bytearray, width: int, height: int, style: str) -> None:
        for y in range(height):
            for x in range(width):
                if style == "warm_gradient":
                    ratio = y / max(height - 1, 1)
                    color = (
                        int(143 + (244 - 143) * ratio),
                        int(73 + (137 - 73) * ratio),
                        int(38 + (66 - 38) * ratio),
                    )
                elif style == "tech_blueprint":
                    base = (9, 57, 97)
                    if x % max(30, width // 20) == 0 or y % max(30, height // 16) == 0:
                        color = (36, 94, 145)
                    else:
                        color = base
                else:
                    color = (27, 38, 59)
                self._set_pixel(pixels, width, x, y, color)

    def _draw_frame(self, pixels: bytearray, width: int, height: int) -> None:
        border = 6
        inset = max(24, width // 20)
        color = (255, 255, 255)
        for offset in range(border):
            self._draw_rect_outline(pixels, width, inset + offset, inset + offset, width - inset - offset, height - inset - offset, color)

    def _draw_rect_outline(self, pixels: bytearray, width: int, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
        for x in range(x1, x2):
            self._set_pixel(pixels, width, x, y1, color)
            self._set_pixel(pixels, width, x, y2 - 1, color)
        for y in range(y1, y2):
            self._set_pixel(pixels, width, x1, y, color)
            self._set_pixel(pixels, width, x2 - 1, y, color)

    def _draw_text(
        self,
        pixels: bytearray,
        width: int,
        height: int,
        text: str,
        start_x: int,
        start_y: int,
        scale: int,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        x = start_x
        y = start_y
        for char in text.upper():
            if char == "\n":
                y += 9 * scale
                x = start_x
                continue
            glyph = FONT_5X7.get(char)
            if glyph:
                self._draw_glyph(pixels, width, height, glyph, x, y, scale, color)
                x += 6 * scale
            else:
                self._draw_placeholder_glyph(pixels, width, height, x, y, scale, color)
                x += 6 * scale
            if x > width - 80:
                y += 9 * scale
                x = start_x
            if y > height - 40:
                break

    def _draw_glyph(
        self,
        pixels: bytearray,
        width: int,
        height: int,
        glyph: tuple[str, ...],
        start_x: int,
        start_y: int,
        scale: int,
        color: tuple[int, int, int],
    ) -> None:
        for row, pattern in enumerate(glyph):
            for col, value in enumerate(pattern):
                if value == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            x = start_x + col * scale + dx
                            y = start_y + row * scale + dy
                            if 0 <= x < width and 0 <= y < height:
                                self._set_pixel(pixels, width, x, y, color)

    def _draw_placeholder_glyph(
        self,
        pixels: bytearray,
        width: int,
        height: int,
        start_x: int,
        start_y: int,
        scale: int,
        color: tuple[int, int, int],
    ) -> None:
        glyph_width = 5 * scale
        glyph_height = 7 * scale
        for x in range(start_x, start_x + glyph_width):
            for y in (start_y, start_y + glyph_height - 1):
                if 0 <= x < width and 0 <= y < height:
                    self._set_pixel(pixels, width, x, y, color)
        for y in range(start_y, start_y + glyph_height):
            for x in (start_x, start_x + glyph_width - 1):
                if 0 <= x < width and 0 <= y < height:
                    self._set_pixel(pixels, width, x, y, color)

    def _set_pixel(self, pixels: bytearray, width: int, x: int, y: int, color: tuple[int, int, int]) -> None:
        index = (y * width + x) * 3
        pixels[index : index + 3] = bytes(color)

    def _encode_png(self, width: int, height: int, pixels: bytearray) -> bytes:
        def chunk(chunk_type: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)

        scanlines = bytearray()
        row_size = width * 3
        for row in range(height):
            scanlines.append(0)
            start = row * row_size
            scanlines.extend(pixels[start : start + row_size])
        compressed = zlib.compress(bytes(scanlines), level=9)
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return b"".join(
            [
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", ihdr),
                chunk(b"IDAT", compressed),
                chunk(b"IEND", b""),
            ]
        )
