/* The home page: the portrait fills the first screen, and the sections below
   it are filled from the site's data.

   Latest        papers marked data-selected in publications.html (at most 5)
                 and data/software.json (at most 5)
   News          data/news.json: 11 shown, the older ones behind a button
   Publications  the papers of publications.html, as they are there (at most 11),
                 then a link to it
   Thoughts      the posts in thoughts/posts.json (at most 11), then a link

   A section with nothing in it stays hidden, and so does its menu link. */
(function () {
    'use strict';

    const MAX_LATEST = 5, MAX_LIST = 11;

    const make = (tag, className, text) => {
        const e = document.createElement(tag);
        if (className) e.className = className;
        if (text !== undefined) e.textContent = text;
        return e;
    };

    const shown = new Set();
    function show(id) {
        document.getElementById(id).hidden = false;
        shown.add(id);
    }

    // Menu links to the sections that were filled; the others are hidden
    function linkSections() {
        document.querySelectorAll('.site-nav a[data-section]').forEach(a => {
            const id = a.dataset.section;
            if (shown.has(id)) a.setAttribute('href', '#' + id);
            a.closest('li').hidden = !shown.has(id);
        });
    }

    async function getJSON(url) {
        try {
            const response = await fetch(url);
            return response.ok ? await response.json() : [];
        } catch (error) {
            console.error(`Error loading ${url}:`, error);
            return [];
        }
    }

    // The papers, read from publications.html so that it stays the one place to edit them
    async function getPapers() {
        try {
            const response = await fetch('publications.html');
            if (!response.ok) return [];
            const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
            return [...doc.querySelectorAll('article.paper')].map(article => {
                const fig = article.querySelector('.paper-fig');
                const img = fig && fig.querySelector('img');
                const tint = ((fig && fig.getAttribute('style')) || '').match(/--ph:\s*([^;]+)/);
                return {
                    node: article,
                    id: article.id,
                    title: article.dataset.short || article.querySelector('.paper-title').textContent.trim(),
                    text: article.dataset.tagline || '',
                    image: img ? img.getAttribute('src') : null,
                    tint: tint ? tint[1].trim() : null,
                    selected: article.hasAttribute('data-selected'),
                    onHome: false,
                };
            });
        } catch (error) {
            console.error('Error loading publications.html:', error);
            return [];
        }
    }

    // A card: picture, short title in bold, one line of text
    function card({ title, text, image, tint, href, external }) {
        const a = make('a', 'card');
        a.href = href;
        if (external) { a.target = '_blank'; a.rel = 'noopener'; }
        const fig = make('span', 'card-fig');
        if (image) {
            const img = make('img');
            img.src = image; img.alt = ''; img.loading = 'lazy';
            fig.appendChild(img);
        } else {
            fig.classList.add('placeholder');
            if (tint) fig.style.setProperty('--ph', tint);
        }
        a.append(fig, make('span', 'card-title', title));
        if (text) a.appendChild(make('span', 'card-text', text));
        return a;
    }

    // "2026-11" or any date Date can read -> "11/2026"; anything else as written
    function shortDate(value) {
        const m = /^(\d{4})-(\d{2})/.exec(value);
        if (m) return `${m[2]}/${m[1]}`;
        const d = new Date(value);
        return isNaN(d) ? value : `${String(d.getMonth() + 1).padStart(2, '0')}/${d.getFullYear()}`;
    }

    function row(date, content) {
        const li = make('li');
        li.append(make('span', 'row-date', shortDate(date)), content);
        return li;
    }

    async function fillLatest(papers) {
        const software = (await getJSON('data/software.json')).slice(0, MAX_LATEST);
        const selected = papers.filter(p => p.selected).slice(0, MAX_LATEST);
        // a paper's card leads to it in the Publications section, or on its page
        const href = p => (p.onHome && p.id ? '#' : 'publications.html#') + p.id;
        const shelves = [['latest-papers', selected.map(p => card({ ...p, href: href(p) }))],
                         ['latest-software', software.map(s => card({ title: s.name, text: s.text, image: s.image, href: s.url, external: true }))]];
        for (const [id, cards] of shelves) {
            const shelf = document.getElementById(id);
            shelf.append(...cards);
            shelf.hidden = shelf.previousElementSibling.hidden = cards.length === 0;
        }
        if (selected.length || software.length) show('latest');
    }

    async function fillNews() {
        const news = await getJSON('data/news.json');
        if (!news.length) return;
        const list = document.getElementById('news-list');
        news.forEach((item, i) => {
            const text = make('span', 'row-text');
            text.innerHTML = item.text;   // our own file: may hold links and emphasis
            const li = row(item.date, text);
            li.hidden = i >= MAX_LIST;
            list.appendChild(li);
        });
        if (news.length > MAX_LIST) {
            const button = make('button', 'see-more');
            button.type = 'button';
            button.append(make('span', '', 'Older news'), ` (${news.length - MAX_LIST})`);
            button.firstChild.setAttribute('data-i18n', 'home.olderNews');
            button.addEventListener('click', () => {
                list.querySelectorAll('li[hidden]').forEach(li => { li.hidden = false; });
                button.remove();
            });
            list.after(button);
            window.i18n?.apply(button.parentNode);
        }
        show('news');
    }

    // The papers as on their page: figure, title, authors, abstract and links
    function fillPublications(papers) {
        if (!papers.length) return;
        const list = document.getElementById('publications-list');
        for (const paper of papers.slice(0, MAX_LIST)) {
            const article = document.importNode(paper.node, true);
            // under the section's heading, a paper's title is one level down
            const title = article.querySelector('h2.paper-title');
            if (title) {
                const h3 = make('h3', title.className);
                h3.append(...title.childNodes);
                title.replaceWith(h3);
            }
            const button = article.querySelector('.more');
            if (button) button.addEventListener('click', () => {
                const open = article.querySelector('.abstract').classList.toggle('open');
                button.textContent = open ? 'Show less' : 'Read more';
            });
            list.appendChild(article);
            paper.onHome = true;
        }
        show('publications');
    }

    async function fillThoughts() {
        let posts = [];
        try { posts = await window.posts.load(); } catch (error) { console.error(error); }
        if (!posts.length) return;
        const list = document.getElementById('thoughts-list');
        for (const post of posts.slice(0, MAX_LIST)) {
            const a = make('a', 'row-title');
            a.innerHTML = post.title;   // our own posts: may hold <em>, as on the thoughts page
            a.href = `thoughts/post.html?md=${encodeURIComponent(post.mdFile)}`;
            list.appendChild(row(post.date, a));
        }
        show('thoughts');
    }

    // The portrait centred in the first screen: the menu starts above it and,
    // being sticky, rides up with the first scroll until it stays at the top.
    function placeHero() {
        const nav = document.querySelector('.site-nav'), hero = document.querySelector('.home-hero');
        const used = nav.offsetHeight + hero.offsetHeight;
        // on a phone whose screen it does not fit, the menu starts at the very
        // top, on the menu button's line
        const top = Math.max(window.innerWidth < 600 ? 0 : 20, (window.innerHeight - used) / 2);
        const root = document.documentElement.style;
        root.setProperty('--hero-top', `${top}px`);
        root.setProperty('--hero-bottom', `${Math.max(40, window.innerHeight - top - used)}px`);
    }

    function watchNav() {
        const nav = document.querySelector('.site-nav');
        const update = () => nav.classList.toggle('stuck', nav.getBoundingClientRect().top <= 0.5);
        window.addEventListener('scroll', update, { passive: true });
        update();
    }

    // On phones the abstract is folded to a few lines (styles.css)
    function foldSummary() {
        const button = document.querySelector('.summary-more');
        const text = document.querySelector('.about-me .summary-text');
        if (!button || !text) return;
        button.addEventListener('click', () => {
            const open = text.classList.toggle('open');
            button.setAttribute('data-i18n', open ? 'home.showLess' : 'home.readMore');
            button.textContent = open ? 'Show less' : 'Read more';
            window.i18n?.apply(button.parentNode);
            placeHero();
        });
    }

    async function init() {
        foldSummary();
        placeHero();
        watchNav();
        window.addEventListener('resize', placeHero, { passive: true });
        if (document.fonts) document.fonts.ready.then(placeHero);
        const papers = await getPapers();
        fillPublications(papers);
        await Promise.all([fillLatest(papers), fillNews(), fillThoughts()]);
        linkSections();
        // a link straight to a section (index.html#news) lands once the sections are filled
        const target = location.hash && document.getElementById(location.hash.slice(1));
        if (target && !target.hidden) target.scrollIntoView();
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
