"""Draws the AETHERFRAME icon and writes native/win/aetherframe.ico (uncompressed 32-bit BMP entries: 16..128 px).
BMP entries (not PNG-compressed) so that every resource compiler and Inno Setup accept the file."""
import struct, sys, os
from PIL import Image, ImageDraw, ImageFilter

S = 1024  # drawing size; every icon size is a downscale of this


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def draw():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # background: rounded square, vertical gradient navy -> indigo
    bg = Image.new("RGBA", (S, S))
    px = bg.load()
    top, bot = (10, 16, 34), (30, 44, 104)
    for y in range(S):
        c = lerp(top, bot, y / (S - 1))
        for x in range(S):
            px[x, y] = c + (255,)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((24, 24, S - 24, S - 24), radius=int(S * 0.22), fill=255)
    img.paste(bg, (0, 0), mask)

    def frame(box, color, width, fill=None):
        layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle(box, radius=int(S * 0.07), outline=color, width=width, fill=fill)
        return layer

    w = int(S * 0.34)           # frame size
    h = int(S * 0.26)
    cx, cy = S // 2, S // 2
    # three frames moving up-right: real frame, generated frame (centre, brightest), real frame
    boxes = [
        (cx - w // 2 - int(S * 0.15), cy - h // 2 + int(S * 0.15), cx + w // 2 - int(S * 0.15), cy + h // 2 + int(S * 0.15)),
        (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2),
        (cx - w // 2 + int(S * 0.15), cy - h // 2 - int(S * 0.15), cx + w // 2 + int(S * 0.15), cy + h // 2 - int(S * 0.15)),
    ]
    # soft glow behind the generated (middle) frame
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(boxes[1], radius=int(S * 0.07), fill=(94, 234, 212, 150))
    glow = glow.filter(ImageFilter.GaussianBlur(S * 0.05))
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, frame(boxes[0], (120, 150, 255, 150), int(S * 0.028)))
    img = Image.alpha_composite(img, frame(boxes[2], (120, 150, 255, 220), int(S * 0.028)))
    img = Image.alpha_composite(img, frame(boxes[1], (94, 234, 212, 255), int(S * 0.04), fill=(94, 234, 212, 70)))
    return img


def ico_entry_bmp(im):
    w, h = im.size
    px = im.convert("RGBA").load()
    xor = bytearray()
    for y in range(h - 1, -1, -1):            # bottom-up
        for x in range(w):
            r, g, b, a = px[x, y]
            xor += bytes((b, g, r, a))
    row = ((w + 31) // 32) * 4
    andmask = bytes(row * h)                    # all zero: the alpha channel does the work
    hdr = struct.pack("<IiiHHIIiiII", 40, w, h * 2, 1, 32, 0, len(xor) + len(andmask), 0, 0, 0, 0)
    return hdr + bytes(xor) + andmask


def main(out):
    big = draw()
    sizes = [16, 24, 32, 48, 64, 128]
    blobs = [ico_entry_bmp(big.resize((s, s), Image.LANCZOS)) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(sizes))
    off = 6 + 16 * len(sizes)
    entries = b""
    for s, bl in zip(sizes, blobs):
        entries += struct.pack("<BBBBHHII", s, s, 0, 0, 1, 32, len(bl), off)
        off += len(bl)
    with open(out, "wb") as f:
        f.write(head + entries + b"".join(blobs))
    big.resize((256, 256), Image.LANCZOS).save(os.path.splitext(out)[0] + "_preview.png")
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "aetherframe.ico")
