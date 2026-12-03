// The posts listed in thoughts/posts.json, read from their front matter,
// newest first. Used by the thoughts page and the home page, both at the
// site's root. Rejects only if posts.json cannot be fetched at all.
window.posts = {
    async load() {
        const response = await fetch('thoughts/posts.json');
        const files = response.ok ? await response.json() : [];
        const posts = [];

        for (const mdFile of files) {
            try {
                const response = await fetch(`thoughts/${mdFile}`);
                if (!response.ok) continue;
                posts.push(parsePost(mdFile, await response.text()));
            } catch (error) {
                console.error(`Error loading ${mdFile}:`, error);
            }
        }

        // newest first; a post whose date cannot be read goes last
        const time = post => { const t = Date.parse(post.date); return isNaN(t) ? -Infinity : t; };
        posts.sort((a, b) => { const d = time(b) - time(a); return isNaN(d) ? 0 : d; });
        return posts;
    }
};

// A front matter value without the quotes around it, if any: title: "Àlex's post"
const unquote = value => value.trim().replace(/^(['"])(.*)\1$/, '$2');

// The first paragraph of prose, as plain text: not a heading, an image or a
// block of maths ($$...$$, \[...\], \begin{...}...\end{...}). As first_prose
// in tools/build.py.
function firstProse(content) {
    const isMaths = p => /^(\$\$[\s\S]*\$\$|\\\[[\s\S]*\\\]|\\begin\{[\s\S]*\\end\{[^}]*\})$/.test(p.trim());
    const first = content
        .replace(/<[^>]*>/g, '')                               // HTML tags
        .replace(/^#{1,6}\s.*$/gm, '')                         // headings
        .replace(/\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)/g, '')       // linked images
        .replace(/!\[[^\]]*\]\([^)]*\)/g, '')                     // images
        .split(/\n\s*\n/)
        .find(p => p.trim() && !isMaths(p)) || '';
    return first
        .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')                  // links: their text
        .replace(/[#*`]/g, '')
        .replace(/\s+/g, ' ').trim();
}

// Title, date and tags from the front matter, the text after it, its first
// paragraph of prose as an excerpt, a description for search engines (the
// front matter's description:, or that paragraph cut to 160 characters) and
// the name of its page (thoughts/<slug>.html, made by tools/build.py, which
// reads posts the same way). The title may hold HTML such as <em>.
function parsePost(mdFile, markdown) {
    const frontmatterRegex = /^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$/;
    const match = markdown.match(frontmatterRegex);

    let title = 'Untitled';
    let date = '';
    let tags = [];
    let description = '';
    let content = markdown;

    if (match) {
        const frontmatter = match[1];
        content = match[2];

        const titleMatch = frontmatter.match(/^title:\s*(.+)/m);
        const dateMatch = frontmatter.match(/^date:\s*(.+)/m);
        const tagsMatch = frontmatter.match(/^tags:\s*\[(.+)\]/m);
        const descriptionMatch = frontmatter.match(/^description:\s*(.+)/m);

        if (titleMatch) title = unquote(titleMatch[1]);
        if (dateMatch) date = unquote(dateMatch[1]);
        if (tagsMatch) tags = tagsMatch[1].split(',').map(t => t.trim());
        if (descriptionMatch) description = unquote(descriptionMatch[1]);
    }

    const plain = firstProse(content);
    const excerpt = plain.substring(0, 250).trim() + '...';

    if (!description) {
        const cut = plain.lastIndexOf(' ', 157);
        description = plain.length <= 160 ? plain : plain.slice(0, cut > 0 ? cut : 157) + '…';
    }
    const page = mdFile.replace(/\.md$/, '.html');

    return { mdFile, title, date, tags, excerpt, description, page, content };
}
