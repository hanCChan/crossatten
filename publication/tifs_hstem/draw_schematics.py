"""Editable, hand-laid-out SVG artwork for the three HStem schematics."""

import argparse
import math
from xml.sax.saxutils import escape

import numpy as np

from build_tables import HERE, read_inputs
from paper_style import BLUE, GRAY, INK, OCHRE, TEAL, WIDTH, FONT


PALE = "#e8edf4"
MINT = "#dfede8"
PEACH = "#f0dfcf"
RULE = "#a5a9ab"
CANVAS = 720
STEMS = ("cross_receiver_system", "identification_pipeline", "matched_tokenizers")


def text(x, y, value, size=12, anchor="middle", color=INK, weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}" stroke="none">{escape(str(value))}</text>')


def formula(x, y, parts, color=INK, size=13):
    chunks = []
    for value, subscript in parts:
        if subscript:
            chunks.append(f'<tspan baseline-shift="sub" font-size=".72em">{escape(value)}</tspan>')
        else:
            chunks.append(escape(value))
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="middle" '
            f'fill="{color}">{"".join(chunks)}</text>')


def rect(x, y, w, h, fill="white", color=INK, sw=.85):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" '
            f'stroke="{color}" stroke-width="{sw}"/>')


def path(d, color=INK, width=1, fill="none", dash="", arrow=False):
    tail = ' marker-end="url(#arrow)"' if arrow else ""
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}"'
            f'{tail}{pattern}/>')


def line(x, y, xx, yy, color=INK, width=1, arrow=False, dash=""):
    return path(f"M{x} {y} L{xx} {yy}", color, width, dash=dash, arrow=arrow)


def circle(x, y, r, fill="white", color=INK, sw=.85):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="{sw}"/>'


def group(items, dx=0, dy=0, scale=1):
    return f'<g transform="translate({dx} {dy}) scale({scale})">{"".join(items)}</g>'


def write_svg(file, height, title, description, layers):
    groups = []
    for i, (label, parts) in enumerate(layers, 1):
        groups.append(f'  <g id="layer-{i}" inkscape:groupmode="layer" '
                      f'inkscape:label="{label}">\n    ' + "\n    ".join(parts) + "\n  </g>")
    file.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{WIDTH}in" height="{WIDTH*height/CANVAS:.9f}in" viewBox="0 0 720 {height}" '
        f'font-family="{FONT}" stroke-linecap="round" stroke-linejoin="round" role="img">\n'
        f'  <title>{escape(title)}</title>\n  <desc>{escape(description)}</desc>\n'
        '  <defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" '
        'orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6 3 L0 6 z" '
        f'fill="{INK}"/></marker></defs>\n'
        f'  <rect width="720" height="{height}" fill="white"/>\n'
        + "\n".join(groups) + "\n</svg>\n", encoding="utf-8", newline="\n")


def section(x, y, title, right):
    return [text(x, y, title, 13, "start", weight="bold"),
            line(x, y+5, right, y+5, RULE, .65)]


def radio_board(x, y, scale=1):
    """Generic LoRa module, with a PCB, shield, pins and whip."""
    pieces = [path("M7 14 L7 3 L15 -5", TEAL, 1.6),
              path("M2 17 H49 L54 22 V48 H2 Z", TEAL, 1, MINT),
              rect(14, 23, 25, 17, "white", TEAL),
              rect(20, 27, 13, 9, PALE, TEAL, .6),
              path("M6 30 H11 V22 H41 V26 H48 M5 38 H11 V43 H45 V35 H49", TEAL, .8),
              circle(7, 21, 1.8, "white", TEAL), circle(47, 44, 1.8, "white", TEAL)]
    pieces += [line(i, 48, i, 53, OCHRE, 1.05) for i in range(8, 50, 6)]
    return group(pieces, x, y, scale)


def sdr(x, y, style, color=BLUE, scale=1):
    """Silhouettes distinguish receiver form factors without implying exact models."""
    w, h = [(46, 23), (34, 29), (48, 15)][style]
    p = [path(f"M4 12 V2 L11 -5 M0 12 H{w} L{w+5} 8 H5 Z", color, 1, PALE),
         rect(0, 12, w, h, "white", color),
         path(f"M{w} 12 L{w+5} 8 V{h+8} L{w} {h+12} Z", color, .8, PALE),
         circle(7, 19, 2, PALE, color), rect(w-11, h+6, 7, 3, PALE, color, .7)]
    p += [line(i, 23, i, min(27, h+9), color, .7) for i in range(13, w-11, 3)]
    return group(p, x, y, scale)


def cylinder(x, y):
    return group([path("M0 5 V24 C0 32 52 32 52 24 V5", BLUE, 1, PALE),
                  path("M0 15 C0 23 52 23 52 15 M0 24 C0 32 52 32 52 24", BLUE, .75),
                  '<ellipse cx="26" cy="5" rx="26" ry="5" fill="white" '
                  f'stroke="{BLUE}" stroke-width="1"/>'], x, y)


def tensor(x, y, w, h, depth, color, fill, count=0, focus=None):
    p = [path(f"M0 0 L{depth} {-depth} H{w+depth} L{w} 0 Z", color, .85, "white"),
         path(f"M{w} 0 L{w+depth} {-depth} V{h-depth} L{w} {h} Z", color, .85, fill),
         rect(0, 0, w, h, fill, color)]
    if focus:
        a, b = focus
        p += [rect(round(a*w, 1), 0, round((b-a)*w, 1), h, "white", color, 1.1)]
    for j in range(1, count):
        xx = round(j*w/count, 2)
        p.append(line(xx, 0, xx, h, color, .42))
    return group(p, x, y)


def css_signal():
    t = np.arange(8192)
    phase = t % 1024
    return np.exp(2j*np.pi * (-phase/16 + phase**2/(16*1024)))


def trace(vals, x, y, w, h, color, reference=True):
    vals = np.asarray(vals)
    # The input sequences are schematic. Coordinates of all drawn points survive in the SVG.
    h = h/max(float(np.abs(vals).max()), 1e-9)
    xs = np.linspace(x, x+w, len(vals))
    d = "M" + " L".join(f"{xx:.2f} {y-h*v:.2f}" for xx, v in zip(xs, vals))
    out = [line(x, y, x+w, y, RULE, .5)] if reference else []
    return "".join(out + [path(d, color, .95)])


def rf_link(x, y, xx, yy, color, dashed=False):
    mid = (x+xx)*.5
    return path(f"M{x} {y} Q{mid} {y-15} {xx} {yy}", color, 1.15,
                dash="4 3" if dashed else "", arrow=True)


def model_icon(x, y, color=TEAL):
    return group([tensor(0, 11, 25, 18, 6, color, MINT, 4),
                  tensor(23, 7, 17, 21, 6, color, "white", 4),
                  tensor(42, 3, 14, 22, 6, color, MINT, 3)], x, y)


def system(file, alternative=False):
    chirp = css_signal()[785:929]
    devices, propagation, signals, data, models, labels = [], [], [], [], [], []
    if alternative:
        height = 217
        labels += section(12, 16, "(a) Source receivers", 343)
        labels += section(377, 16, "(b) Held receiver", 708)
        for x, color in [(24, BLUE), (389, OCHRE)]:
            devices.append(radio_board(x, 45, .82))
            propagation.append(rf_link(x+52, 58, x+105, 58, color, color == OCHRE))
            labels.append(text(x+28, 106, "Same enrolled TXs"))
            signals += [trace(chirp.real, x+180, 61, 52, 7, BLUE),
                        trace(chirp.imag, x+180, 80, 52, 7, OCHRE)]
        devices += [sdr(133, 51, 0, BLUE, .85), sdr(155, 62, 2, BLUE, .7),
                    sdr(499, 53, 1, OCHRE, .9)]
        data.append(cylinder(263, 57))
        labels += [text(286, 106, "Labeled source data"), text(595, 106, "Analytic IQ"),
                   text(153, 106, "5 source SDRs"), text(517, 106, "Held SDR")]
        models += [model_icon(239, 134), model_icon(538, 134)]
        labels += [text(266, 184, "Fit and select HStem"), text(565, 184, "Frozen HStem"),
                   text(689, 154, "TX identity"), text(414, 138, "Selected weights", 11)]
        propagation += [line(295, 151, 532, 151, TEAL, 1, True, "5 3"),
                        path("M595 110 V120 H568 V128", INK, arrow=True),
                        path("M286 109 V121 H265 V128", BLUE, arrow=True),
                        line(602, 151, 655, 151, INK, 1, True)]
        labels.append(text(360, 207, "The receiver changes between source fitting and held inference."))
    else:
        height = 210
        labels += section(177, 18, "(a) Fit on five source receivers", 708)
        labels += section(177, 117, "(b) Identify at a held receiver", 708)
        devices += [radio_board(25, 70, .76), radio_board(43, 84, .86), radio_board(60, 99, .9)]
        labels += [text(73, 168, "10 enrolled LoRa TXs", 13, weight="bold"),
                   text(73, 185, "shared by both paths", 11, color=GRAY),
                   text(139, 104, "Wireless", 11, color=GRAY),
                   text(139, 117, "channel", 11, color=GRAY)]
        for xx, yy, style in [(193, 55, 0), (232, 52, 1), (261, 59, 2)]:
            devices.append(sdr(xx, yy, style, BLUE, .72))
        devices.append(sdr(222, 145, 0, OCHRE, .89))
        propagation += [path("M106 103 C125 61 155 43 193 52", BLUE, .95, arrow=True),
                        path("M107 108 C137 41 192 28 233 49", BLUE, .95, arrow=True),
                        path("M108 113 C155 34 233 29 261 55", BLUE, .95, arrow=True),
                        rf_link(108, 126, 216, 145, OCHRE, True)]
        labels += [text(244, 99, "Source SDRs"), text(245, 193, "Held SDR")]
        for y in (59, 151):
            signals += [trace(chirp.real, 326, y, 69, 6.8, BLUE),
                        trace(chirp.imag, 326, y+17, 69, 6.8, OCHRE),
                        text(322, y+3, "I", 11, "end"), text(322, y+20, "Q", 11, "end"),
                        text(360, y+38, "Analytic IQ", 11, color=GRAY)]
        data.append(cylinder(449, 55))
        labels += [text(475, 99, "Labeled source data"), text(579, 99, "Fit HStem"),
                   text(660, 62, "Validate +", 12), text(660, 77, "select weights", 12),
                   text(579, 193, "Frozen HStem"), text(666, 163, "TX identity", 13, weight="bold")]
        models += [model_icon(550, 50), model_icon(550, 142)]
        for x, y, xx in [(297, 67, 313), (403, 67, 443), (505, 67, 546), (615, 67, 628),
                          (275, 159, 312), (403, 159, 545), (615, 159, 633)]:
            propagation.append(line(x, y, xx, y, INK, .95, True))
        propagation.append(path("M660 83 V133 H580 V142", TEAL, 1, dash="5 3", arrow=True))
    write_svg(file, height, "Cross-receiver LoRa identification",
              "Device silhouettes are generic. Waveforms are analytically generated.",
              [("Physical devices", devices), ("Wireless propagation and connectors", propagation),
               ("Signals", signals), ("Source data", data), ("Network operators", models),
               ("Labels", labels)])


def signal_region():
    iq = css_signal()
    iq /= np.sqrt(np.mean(np.abs(iq)**2) + 1e-6)
    f = np.fft.fftfreq(iq.size, 1e-6)
    dft = np.fft.fft(iq)
    ib = np.fft.ifft(dft*(np.abs(f) <= 62500))
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft(ib))))
    spectrum = (spectrum-spectrum.mean())/spectrum.std(ddof=1)
    t = slice(322, 622, 2)
    p = section(10, 16, "(a) RF signal representation", 710)
    for y, val, name, color in [(42, iq.real, "I", BLUE), (63, iq.imag, "Q", OCHRE)]:
        p += [trace(val[t], 27, y, 75, 7.4, color), text(22, y+4, name, 11, "end")]
    p += [text(62, 85, "Aligned IQ"), text(62, 100, "8,192 complex samples", 11),
          line(106, 55, 132, 55, arrow=True), text(152, 58, "RMS", 12),
          line(172, 55, 188, 55, arrow=True),
          line(193, 33, 369, 33, BLUE, .8),
          text(279, 30, "TrueIB", 12, color=BLUE, weight="bold"),
          text(207, 59, "FFT"), text(352, 59, "IFFT"),
          line(220, 55, 245, 55, arrow=True), line(312, 55, 335, 55, arrow=True),
          path("M249 64 H261 V46 H294 V64 H308", BLUE, 1.25),
          path("M261 64 V46 H294 V64 Z", BLUE, .55, PALE),
          text(278, 82, "±62.5 kHz mask", 11),
          line(369, 55, 391, 55, arrow=True)]
    for y, vals, tag, color in [
        (38, ib.real[t], "I", BLUE), (53, ib.imag[t], "Q", OCHRE),
        (68, np.log1p(np.sqrt(np.abs(ib[t])**2+1e-6)) - .68, "A", TEAL),
        (83, np.angle(ib[t])/np.pi, "φ", GRAY)
    ]:
        p += [trace(vals, 407, y, 91, 5.3, color), text(401, y+4, tag, 11, "end")]
    p += [text(452, 100, "Sample index", 11, color=GRAY),
          line(512, 28, 512, 102, RULE, .7, dash="2 2"),
          trace(spectrum[3072:5120:4], 532, 60, 88, 13, BLUE),
          text(527, 64, "S", 11, "end"),
          text(573, 84, "Frequency bin", 11, color=GRAY),
          text(575, 101, "Five views · 8,192 × 5", 11),
          line(620, 55, 642, 55, arrow=True),
          tensor(645, 45, 26, 21, 8, BLUE, PALE, 5),
          tensor(674, 40, 23, 24, 8, BLUE, "white", 5),
          text(677, 85, "Shared CNN", 12),
          text(677, 101, "kernels 7, 5", 11, color=GRAY)]
    return p


def stem_region(stages):
    p = section(10, 121, "(b) HStem tokenizer", 710)
    nodes = [(29, 95, 14, 32, 8192)] + [
        (x, w, depth, s["output_channels"], s["length"])
        for (x, w, depth), s in zip([(180, 82, 17), (332, 68, 20), (480, 54, 20),
                                     (620, 38, 20)], stages)
    ]
    for i, (x, w, dz, channels, length) in enumerate(nodes):
        color = BLUE if i == 0 else TEAL
        p += [tensor(x, 155, w, 26, dz, color, PALE if i == 0 else MINT,
                     max(3, 12-i*2), (.18, .43) if i < 4 else None),
              text(x+w/2, 200, f"{length:,} × {channels}", 13, color=color, weight="bold")]
        if i:
            px, pw, pd, _, _ = nodes[i-1]
            p += [path(f"M{px+pw+pd} 145 L{x} 158 L{x} 179 L{px+pw+pd} 173 Z",
                       TEAL, .55, "#f5f9f7"),
                  line(px+pw+pd+1, 163, x-2, 163, TEAL, 1, True),
                  text(x+w/2, 216,
                       "Conv1D · BN · GELU" if i < 4 else "Affine Conv1D", 11)]
    return p


def attention_region():
    p = section(10, 236, "(c) Attention and TX readout", 710)
    p += [tensor(27, 257, 32, 15, 6, TEAL, MINT, 6),
          text(46, 288, "32 × 64", 11),
          line(70, 264, 91, 264, arrow=True),
          text(132, 259, "Linear + position", 11.5),
          text(132, 274, "+ input LN", 11.5),
          line(182, 264, 201, 264, arrow=True),
          rect(205, 251, 80, 24, PALE, BLUE),
          text(245, 267, "4-head MHA ×2", 11.5),
          line(288, 264, 306, 264, arrow=True),
          text(326, 268, "LN"), line(341, 264, 358, 264, arrow=True),
          text(391, 268, "Mean pool"), line(421, 264, 443, 264, arrow=True),
          text(467, 268, "Linear"), line(488, 264, 509, 264, arrow=True),
          text(552, 268, "10 TX logits"), line(594, 264, 614, 264, arrow=True)]
    p += [rect(622+7*i, 255, 6, 16, PALE if i % 2 == 0 else "white", BLUE, .72)
          for i in range(10)]
    p += [path("M245 276 V291 H67 V310", BLUE, .8, dash="3 2"),
          text(7, 317, "One block", 11, "start", BLUE),
          line(71, 312, 93, 312, arrow=True), text(152, 314, "Linear Q, K, V", 11.5),
          text(152, 332, "32 × 16 per head", 11, color=GRAY),
          line(207, 312, 232, 312, arrow=True),
          text(302, 316, "softmax(QKᵀ/4)V", 13),
          line(370, 312, 399, 312, arrow=True),
          text(469, 316, "Concat + output linear", 11.5),
          line(536, 312, 570, 312, arrow=True), circle(579, 312, 8, "white", BLUE),
          text(579, 316, "+", 13),
          path("M77 312 V294 H579 V302", BLUE, .85, arrow=True),
          text(394, 292, "Residual · 32 × 64", 10.5, color=BLUE),
          line(589, 312, 615, 312, arrow=True), text(636, 316, "LN"),
          line(650, 312, 681, 312, arrow=True)]
    return p


def architecture(file, data, alternative=False):
    stages = data["method_geometry"]["hierarchical_stages"]
    if alternative:
        # A split plate puts the tokenizer first and treats representation and readout as insets.
        a = group(signal_region(), 4, 115, .77)
        b = group(stem_region(stages), 0, -106, 1)
        c = group(attention_region(), 4, 28, .77)
        d = [line(575, 115, 575, 201, RULE, .65),
             text(645, 158, "The shared CNN"), text(645, 173, "produces h ∈ ℝ⁸¹⁹²×³²."),
             text(645, 194, "All tensors show"), text(645, 209, "positions × channels.")]
        height = 297
        layers = [("Feature tensors", [b]), ("RF representation", [a] + d), ("Readout", [c])]
    else:
        height = 341
        layers = [("RF representation and signals", signal_region()),
                  ("Feature tensors and local operators", stem_region(stages)),
                  ("Attention, residual and classifier", attention_region())]
    write_svg(file, height, "Signal, hierarchical tokens, and attention readout",
              "Signal traces are analytic. Stage shapes and operators describe the frozen network.",
              layers)


def dependency_rows(stages, token):
    """Inclusive index ranges reached by backward convolution, before clipping."""
    lo = hi = token
    rows = [(lo, hi)]
    for stage in reversed(stages):
        stride, pad, k = (stage[item] for item in ("stride", "padding", "kernel"))
        lo, hi = stride*lo-pad, stride*hi-pad+k-1
        rows.append((lo, hi))
    return rows


def local_graph(stages, left, right, top):
    rows = dependency_rows(stages, 1)
    span = stages[-1]["local_support"]
    first = stages[-1]["center"] + stages[-1]["token_jump"]
    lo, hi = rows[-1]
    assert (span, first, lo, hi) == (350, 383.5, 214, 553)
    x = lambda i: left + (i-208)/(559-208)*(right-left)
    coords = [(stages[i]["center"], stages[i]["token_jump"]) for i in range(3, -1, -1)]
    coords.append((0, 1))
    y = [top+23*i for i in range(5)]
    p = []
    for row in range(1, 5):
        start, stop = rows[row]
        prior_start, prior_stop = rows[row-1]
        center, jump = coords[row]
        prior_center, prior_jump = coords[row-1]
        stage = stages[-row]
        def point(i): return x(center + i*jump)
        for parent in sorted({prior_start, (prior_start+prior_stop)//2, prior_stop}):
            xx = x(prior_center+parent*prior_jump)
            k0 = parent*stage["stride"]-stage["padding"]
            k1 = k0+stage["kernel"]-1
            p.append(path(f"M{xx:.2f} {y[row-1]+4} "
                          f"L{point(k0):.2f} {y[row]-3} L{point(k1):.2f} {y[row]-3} Z",
                          TEAL, .65, "#f0f6f3"))
        p.append(line(point(start), y[row], point(stop), y[row], TEAL, 1.05))
        count = stop-start+1
        positions = range(start, stop+1) if count <= 20 else sorted({start, stop, *range(start, stop+1, math.ceil(count/20))})
        p.extend(circle(round(point(i), 2), y[row], 1.45 if count > 20 else 2.05, "white", TEAL, .85)
                 for i in positions)
    p += [circle(round(x(first), 2), y[0], 3.5, TEAL, TEAL)]
    for j, (start, stop) in enumerate(rows):
        stage = 4-j
        support = stages[stage-1]["local_support"] if stage else 11
        name = f"h{chr(8320+stage)}" if stage else "h"
        idx = f"{start}" if start == stop else f"{start}–{stop}"
        p += [text(left-9, y[j]+4, f"{name}  [{idx}]", 11, "end"),
              text(right+12, y[j]+4, f"R = {support}", 11, "start", TEAL)]
    return p


def support_axis(data, y):
    last = data["method_geometry"]["hierarchical_stages"][-1]
    c, jump, size = last["center"], last["token_jump"], last["local_support"]
    start = c-(size-1)/2
    x = lambda v: 83 + (v+64)*.78
    p = section(10, y, "(c) Shared convolution-path support on the five-view index", 710)
    for j in (0, 1):
        yy = y+29+j*18
        left = start+j*jump
        p += [rect(x(left), yy, size*.78, 12, MINT if j == 0 else PALE, TEAL if j == 0 else BLUE),
              line(x(c+j*jump), yy-3, x(c+j*jump), yy+15, INK, 1),
              text(69, yy+9, f"Token {j}", 11, "end")]
    for v in range(-43, 0, 8):
        p += [line(x(v), y+41, x(min(v+12, 0)), y+29 if v+12 <= 0 else y+36, GRAY, .7)]
    p += [line(x(0), y+26, x(0), y+67, GRAY, .75, dash="3 2"),
          line(x(start+jump), y+45, x(start+size-1), y+45, OCHRE, 2),
          text(x(start+(jump+size-1)/2), y+24, f"{size-jump} overlap", 11, color=OCHRE),
          line(x(c)+2, y+67, x(c+jump)-2, y+67, INK, .8),
          line(x(c), y+64, x(c), y+70, INK, .8),
          line(x(c+jump), y+64, x(c+jump), y+70, INK, .8),
          text(x(c+jump/2), y+80, f"{jump} center to center", 11),
          text(x(c), y+61, f"{c:.1f}", 11, "end"),
          text(632, y+37, f"{size} positions per token", 12),
          text(632, y+55, "Hatching marks padding", 11, color=GRAY),
          text(x(0), y+79, "0", 11)]
    return p


def direct_path(y):
    p = []
    for i in range(8):
        yy = y+12*i
        p += [rect(49, yy, 119, 7, PALE, BLUE, .65),
              line(57+i*13, yy, 57+i*13, yy+7, BLUE, .65),
              line(169, yy+3.5, 217, yy+3.5, BLUE, .65, True),
              rect(222, yy, 13, 7, "white", BLUE, .75),
              line(236, yy+3.5, 271, y+45, BLUE, .65)]
    p += [text(108, y-7, "340 positions of h", 12, color=BLUE),
          text(228, y-7, "Group outputs", 11),
          rect(272, y+36, 16, 18, PALE, BLUE), text(280, y+48, "P", 12),
          line(289, y+45, 313, y+45, BLUE, 1, True),
          text(108, y+107, "8 groups · k = 340", 11), text(257, y+107, "Pointwise mix", 11)]
    return p


def matched(file, data, alternative=False):
    stages = data["method_geometry"]["hierarchical_stages"]
    summary = {r["arm"]: r for r in data["structure"]["summary"]}
    counts = {r["arm"]: r["params"] for r in data["method_geometry"]["accounting"]}
    def metric(arm):
        return f'{summary[arm]["accuracy_pct"]:.3f}% · {counts[arm]:,} parameters'
    if alternative:
        height = 391
        lp = section(10, 15, "(a) Long-Patch projection", 708) + direct_path(41)
        lp += [formula(505, 72, [("z", 0), ("LP", 1), (" = W", 0), ("LP", 1), (" h + b", 0), ("LP", 1)], size=15),
               text(505, 91, "Grouped spatial projection, then pointwise mixing", 12),
               text(505, 119, metric("LP"), 12, color=BLUE, weight="bold")]
        hs = section(10, 171, "(b) HStem backward dependency tree", 708)
        hs += local_graph(stages, 155, 509, 193)
        hs += [formula(616, 215, [("Input-dependent J", 0), ("H", 1), ("(h)", 0)], TEAL, 12),
               text(616, 238, "Each branch follows an", 11), text(616, 252, "actual tap interval.", 11),
               text(634, 276, metric("H0"), 11, color=TEAL)]
        common = support_axis(data, 20)
        layers = [("Long-Patch", lp), ("HStem dependencies", hs),
                  ("Registered support", [group(common, 0, 291, .95)])]
    else:
        height = 281
        lp = section(10, 16, "(a) Direct long projection", 333) + direct_path(45)
        lp += [formula(170, 169, [("z", 0), ("LP", 1), (" = W", 0), ("LP", 1), (" h + b", 0), ("LP", 1)], BLUE),
               text(170, 186, metric("LP"), 12, color=BLUE, weight="bold")]
        hs = section(353, 16, "(b) Progressive local aggregation", 709)
        hs += local_graph(stages, 427, 622, 41)
        hs += [text(525, 150, "Selected branches show convolution fan-in", 11, color=GRAY),
               formula(525, 169, [("BN + GELU in stages 1–3 · input-dependent J", 0), ("H", 1), ("(h)", 0)], TEAL, 12),
               text(525, 186, metric("H0"), 12, color=TEAL, weight="bold")]
        shared = group(support_axis(data, 18), 25, 184, .93)
        layers = [("Long-Patch projection", lp), ("HStem dependency tree", hs),
                  ("Matched support, centers, and padding", [shared])]
    write_svg(file, height, "Direct and hierarchical RF token formation",
              "The HStem dependency tree is traced backward from token 1. The last panel compares adjacent supports.",
              layers)


def generate(folder, alternative=False):
    folder.mkdir(parents=True, exist_ok=True)
    data, _ = read_inputs()
    system(folder / f"{STEMS[0]}.svg", alternative)
    architecture(folder / f"{STEMS[1]}.svg", data, alternative)
    matched(folder / f"{STEMS[2]}.svg", data, alternative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alternatives", action="store_true")
    args = parser.parse_args()
    generate(HERE / "figures")
    if args.alternatives:
        generate(HERE / "output/figure_review/alternatives", alternative=True)
