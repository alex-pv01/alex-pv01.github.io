#!/usr/bin/env python3
"""Make the icon font: the Bootstrap Icons the site uses, and no others.

The whole font is 130 KB for some 2,000 icons, of which the site shows about
a dozen. To use another icon, add its name (https://icons.getbootstrap.com/)
to ICONS and run

    pip install fonttools brotli
    python3 tools/icons.py

It downloads Bootstrap Icons, writes fonts/bootstrap-icons.woff2 with only
the icons in ICONS, and writes their classes (<i class="bi bi-NAME">) in
styles.css, between the ICONS markers. Unlike tools/build.py it needs those
two packages, and the network.
"""
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

from fontTools import subset

ROOT = Path(__file__).resolve().parent.parent
VERSION = '1.11.3'
CDN = f'https://cdn.jsdelivr.net/npm/bootstrap-icons@{VERSION}/font/'

ICONS = [
    # the links of the home page and of the pages' titles
    'linkedin', 'mortarboard-fill', 'github', 'twitter-x', 'envelope-at', 'substack',
    # the menu button, and the theme button (js/theme.js swaps moon and sun)
    'three-dots-vertical', 'moon-fill', 'sun-fill',
    # drawn by styles.css itself, by code point (content: "\F1C5" and so on)
    'box-arrow-up-right', 'quote', 'arrow-bar-right', 'text-paragraph',
]

START = '/* ICONS: made by tools/icons.py from Bootstrap Icons (MIT: fonts/LICENSE-bootstrap-icons.txt); run it again, do not edit */\n'
END = '/* end of ICONS */\n'


def main():
    with tempfile.TemporaryDirectory() as tmp:
        font, names = Path(tmp) / 'bootstrap-icons.woff2', Path(tmp) / 'bootstrap-icons.json'
        for path, name in [(font, 'fonts/bootstrap-icons.woff2'), (names, 'bootstrap-icons.json')]:
            urllib.request.urlretrieve(CDN + name, path)
        codes = json.loads(names.read_text(encoding='utf-8'))
        missing = [name for name in ICONS if name not in codes]
        if missing:
            sys.exit(f'tools/icons.py: no such icon in Bootstrap Icons {VERSION}: {", ".join(missing)}')

        options = subset.Options()
        options.flavor = 'woff2'
        options.layout_features = []
        options.name_IDs = ['*']
        loaded = subset.load_font(str(font), options)
        subsetter = subset.Subsetter(options)
        subsetter.populate(unicodes=[codes[name] for name in ICONS])
        subsetter.subset(loaded)
        target = ROOT / 'fonts' / 'bootstrap-icons.woff2'
        subset.save_font(loaded, str(target), options)
        print(f'fonts/bootstrap-icons.woff2: {len(ICONS)} icons, {target.stat().st_size} bytes')

    css = (START
           + "@font-face {\n"
             "    font-family: 'bootstrap-icons';\n"
             "    src: url('fonts/bootstrap-icons.woff2') format('woff2');\n"
             "    font-display: block;\n"
             "}\n\n"
             '.bi::before,\n[class^="bi-"]::before,\n[class*=" bi-"]::before {\n'
             '    display: inline-block;\n'
             '    font-family: bootstrap-icons !important;\n'
             '    font-style: normal;\n'
             '    font-weight: normal !important;\n'
             '    font-variant: normal;\n'
             '    text-transform: none;\n'
             '    line-height: 1;\n'
             '    vertical-align: -0.125em;\n'
             '    -webkit-font-smoothing: antialiased;\n'
             '    -moz-osx-font-smoothing: grayscale;\n'
             '}\n\n'
           + ''.join(f'.bi-{name}::before {{ content: "\\{codes[name]:x}"; }}\n' for name in ICONS)
           + END)
    styles = ROOT / 'styles.css'
    text = styles.read_text(encoding='utf-8')
    block = re.compile(re.escape(START) + r'.*?' + re.escape(END), re.S)
    if not block.search(text):
        sys.exit('tools/icons.py: styles.css has no ICONS markers')
    styles.write_text(block.sub(lambda m: css, text), encoding='utf-8')
    print('styles.css: icon classes written')


if __name__ == '__main__':
    main()
