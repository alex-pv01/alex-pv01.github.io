#!/usr/bin/env python3
"""Make a page of its own for each post, and the sitemap.

Run it after adding, changing or removing a post, or after editing
thoughts/post.html:

    python3 tools/build.py

For each file listed in thoughts/posts.json it writes thoughts/<slug>.html: a
copy of thoughts/post.html with the post's title, description and address
already in its <head>. Search engines other than Google, and the link previews
of LinkedIn, X, WhatsApp or Slack, do not run JavaScript and only see what is
written there. The text itself is still rendered in the browser from <slug>.md.
Pages it made for posts no longer listed are removed. It also rewrites
sitemap.xml, which lists the papers' project pages (papers/*.html) too.

While posts.json is empty the thoughts page has nothing on it: the script
then hides the links to it (every <li data-posts> in the site's pages gets
hidden), marks it noindex and leaves it out of the sitemap, and undoes all
three once there is a post.

Only the standard library is used.
"""
import datetime
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = 'https://alex-pv01.github.io/'
# The pages listed in the sitemap besides the posts, the papers' project
# pages (papers/*.html), and the thoughts page once there are posts
PAGES = ['', 'publications.html']
MARK = '<!-- Made by tools/build.py'


def unquote(value):
    value = value.strip()
    match = re.match(r'^([\'"])(.*)\1$', value)
    return match.group(2) if match else value


# A paragraph that is only display maths: $$...$$, \[...\] or \begin{...}...\end{...}
MATHS = re.compile(r'\$\$[\s\S]*\$\$|\\\[[\s\S]*\\\]|\\begin\{[\s\S]*\\end\{[^}]*\}')


def first_prose(content):
    """The first paragraph of prose, as plain text: not a heading, an image or
    a block of maths. As firstProse in js/posts.js."""
    text = re.sub(r'<[^>]*>', '', content)
    text = re.sub(r'^#{1,6}\s.*$', '', text, flags=re.M)
    text = re.sub(r'\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)', '', text)   # linked images
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)                     # images
    first = next((p for p in re.split(r'\n\s*\n', text)
                  if p.strip() and not MATHS.fullmatch(p.strip())), '')
    first = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', first)               # links: their text
    return ' '.join(re.sub(r'[#*`]', '', first).split())


def read_post(md_file, text):
    """Title, date and description, read as parsePost in js/posts.js does.
    Stops the build on a title that would break the page or a date that is
    not YYYY-MM-DD."""
    match = re.match(r'^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$', text)
    front, content = (match.group(1), match.group(2)) if match else ('', text)

    def field(name):
        found = re.search(rf'^{name}:\s*(.+)', front, re.M)
        return unquote(found.group(1)) if found else ''

    title = field('title') or 'Untitled'
    # the title may hold HTML such as <em>, so a < that is not a tag would
    # open one and swallow the rest of the page
    if re.search(r'<[A-Za-z/!?]', re.sub(r'<[A-Za-z/][^<>]*>', '', title)):
        sys.exit(f'tools/build.py: the title of thoughts/{md_file} has a "<" that is not a tag; write it as &lt;')

    date = field('date')
    try:
        datetime.date.fromisoformat(date if re.fullmatch(r'\d{4}-\d{2}-\d{2}', date) else '')
    except ValueError:
        sys.exit(f'tools/build.py: thoughts/{md_file} needs date: YYYY-MM-DD, not {date!r}')

    description = field('description')
    if not description:
        plain = first_prose(content)
        cut = plain.rfind(' ', 0, 158)
        description = plain if len(plain) <= 160 else plain[:cut if cut > 0 else 157] + '…'
        if len(description) < 70:
            print(f'thoughts/{md_file}: its description is short ({description!r}); '
                  'write one in its front matter: description: ...', file=sys.stderr)
    return {'title': title, 'date': date, 'description': description}


def replace_once(page, old, new, md_file):
    if page.count(old) != 1:
        sys.exit(f'tools/build.py: thoughts/post.html no longer has {old!r} once; '
                 f'update the script before building {md_file}')
    return page.replace(old, new)


def make_page(template, md_file, post):
    slug = md_file[:-3]
    url = f'{SITE}thoughts/{slug}.html'
    plain = html.unescape(re.sub(r'<[^>]*>', '', post['title']))   # "k &lt; n" -> "k < n", escaped again below
    attr = lambda s: html.escape(s, quote=True)
    head = (f'    <link rel="canonical" href="{url}">\n'
            f'    <meta property="og:url" content="{url}">\n'
            f'    <meta property="article:published_time" content="{post["date"]}">\n')

    page = template
    for old, new in [
        ('<!DOCTYPE html>\n', f'<!DOCTYPE html>\n{MARK} from post.html and {md_file}: '
                              'edit those and run it again -->\n'),
        ('<title>Thoughts · Àlex Pujol Vidal</title>', f'<title>{html.escape(plain)} · Àlex Pujol Vidal</title>'),
        ('<meta name="description" content="Thoughts by Àlex Pujol Vidal on research, technology and ideas.">\n',
         f'<meta name="description" content="{attr(post["description"])}">\n' + head),
        ('<meta property="og:title" content="Thoughts · Àlex Pujol Vidal">', f'<meta property="og:title" content="{attr(plain)}">'),
        ('<meta property="og:description" content="Thoughts by Àlex Pujol Vidal on research, technology and ideas.">',
         f'<meta property="og:description" content="{attr(post["description"])}">'),
        ("    <!-- Only the posts' own pages are for search engines: tools/build.py takes these two lines out of them -->\n"
         '    <meta name="robots" content="noindex">\n', ''),
        ('<body>', f'<body data-post="{md_file}">'),
        ('<h1 id="post-title"><span data-i18n="post.loading">Loading...</span></h1>',
         f'<h1 id="post-title"><span style="color: var(--highlight-first);">À: </span>{post["title"]}</h1>'),
        ('<span style="color: var(--text-secondary);" id="post-date"></span>',
         f'<span style="color: var(--text-secondary);" id="post-date">{html.escape(post["date"])}</span>'),
    ]:
        page = replace_once(page, old, new, md_file)
    return page


def mark_posts(has_posts):
    """Show the links to the thoughts page, and let search engines index it,
    only when it has posts."""
    li = '<li data-posts>' if has_posts else '<li data-posts hidden>'
    noindex = re.compile(r'^([ \t]*)(<!-- noindex while there are no posts[^\n]*-->\n)'
                         r'(?:[ \t]*<meta name="robots" content="noindex">\n)?', re.M)
    for page in sorted(ROOT.glob('*.html')) + sorted(ROOT.glob('papers/*.html')) + [ROOT / 'thoughts' / 'post.html']:
        text = page.read_text(encoding='utf-8')
        new = re.sub(r'<li data-posts(?: hidden)?>', li, text)
        new = noindex.sub(lambda m: m.group(1) + m.group(2) + (
            '' if has_posts else f'{m.group(1)}<meta name="robots" content="noindex">\n'), new)
        if new != text:
            page.write_text(new, encoding='utf-8')
            print(f'{page.relative_to(ROOT)}: thoughts page {"shown" if has_posts else "hidden"}')


def main():
    thoughts = ROOT / 'thoughts'
    listed = json.loads((thoughts / 'posts.json').read_text(encoding='utf-8'))
    # every post read, and any mistake found, before anything is written
    posts = {}
    for md_file in listed:
        if not re.fullmatch(r'[\w-]+\.md', md_file):
            sys.exit(f'tools/build.py: {md_file!r} in posts.json is not a plain <slug>.md name')
        if not (thoughts / md_file).exists():
            sys.exit(f'tools/build.py: thoughts/{md_file} is listed in posts.json but missing')
        target = thoughts / f'{md_file[:-3]}.html'
        if target.exists() and MARK not in target.read_text(encoding='utf-8'):
            sys.exit(f'tools/build.py: thoughts/{target.name} was not made by this script; rename {md_file}')
        posts[md_file] = read_post(md_file, (thoughts / md_file).read_text(encoding='utf-8'))

    # before the posts' pages, which are copies of post.html
    mark_posts(bool(listed))
    template = (thoughts / 'post.html').read_text(encoding='utf-8')

    made, dates = set(), {}
    for md_file, post in posts.items():
        target = thoughts / f'{md_file[:-3]}.html'
        target.write_text(make_page(template, md_file, post), encoding='utf-8')
        made.add(target.name)
        dates[target.name] = post['date']
        print(f'thoughts/{target.name}')

    for page in thoughts.glob('*.html'):
        if page.name not in made and MARK in page.read_text(encoding='utf-8'):
            page.unlink()
            print(f'removed thoughts/{page.name}')

    papers = [f'papers/{page.name}' for page in sorted(ROOT.glob('papers/*.html'))]
    urls = [f'  <url><loc>{SITE}{path}</loc></url>' for path in PAGES + papers + (['thoughts.html'] if made else [])]
    for name in sorted(made):
        urls.append(f'  <url><loc>{SITE}thoughts/{name}</loc><lastmod>{dates[name]}</lastmod></url>')
    (ROOT / 'sitemap.xml').write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + '\n'.join(urls) + '\n</urlset>\n', encoding='utf-8')
    print(f'sitemap.xml: {len(urls)} pages')


if __name__ == '__main__':
    main()
