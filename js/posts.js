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

        posts.sort((a, b) => new Date(b.date) - new Date(a.date));
        return posts;
    }
};

// Title, date and tags from the front matter, and the first paragraph as an excerpt
function parsePost(mdFile, markdown) {
    const frontmatterRegex = /^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$/;
    const match = markdown.match(frontmatterRegex);

    let title = 'Untitled';
    let date = '';
    let tags = [];
    let content = markdown;

    if (match) {
        const frontmatter = match[1];
        content = match[2];

        const titleMatch = frontmatter.match(/title:\s*(.+)/);
        const dateMatch = frontmatter.match(/date:\s*(.+)/);
        const tagsMatch = frontmatter.match(/tags:\s*\[(.+)\]/);

        if (titleMatch) title = titleMatch[1].replace(/['"]/g, '');
        if (dateMatch) date = dateMatch[1].replace(/['"]/g, '');
        if (tagsMatch) tags = tagsMatch[1].split(',').map(t => t.trim());
    }

    const firstParagraph = content
        .replace(/<[^>]*>/g, '') // Remove HTML tags
        .replace(/[#*`]/g, '') // Remove markdown symbols
        .split('\n\n')
        .find(p => p.trim().length > 0) || '';
    const excerpt = firstParagraph.substring(0, 250).trim() + '...';

    return { mdFile, title, date, tags, excerpt };
}
