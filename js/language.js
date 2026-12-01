// Language management
(function() {
    'use strict';

    let currentTranslations = {};

    // Load translations from JSON file
    async function loadTranslations(lang) {
        try {
            const response = await fetch(`/translations/${lang}.json`);
            if (!response.ok) {
                console.error(`Failed to load translations for ${lang}`);
                return null;
            }
            return await response.json();
        } catch (error) {
            console.error(`Error loading translations for ${lang}:`, error);
            return null;
        }
    }

    // Get nested value from object using dot notation (e.g., "nav.home")
    function getNestedValue(obj, path) {
        return path.split('.').reduce((curr, key) => curr?.[key], obj);
    }

    // Apply translations to all elements with data-i18n attribute under root
    function applyTranslations(translations, root = document) {
        if (!translations) return;

        const elements = root.querySelectorAll('[data-i18n]');
        elements.forEach(element => {
            const key = element.getAttribute('data-i18n');
            const translation = getNestedValue(translations, key);

            if (translation) {
                // Check if this element should use innerHTML (for content with HTML tags)
                const useHTML = element.hasAttribute('data-i18n-html');

                if (useHTML) {
                    element.innerHTML = translation;
                } else {
                    element.textContent = translation;
                }
            }
        });

        // Update document title based on current page
        if (root === document) updateDocumentTitle(translations);
    }

    // Title and meta description keys per page; pages not listed here
    // (e.g. thoughts/post.html) set their own title and description.
    const PAGE_META = {
        'index.html': { description: 'meta.description' },
        'about.html': { title: 'meta.titleAbout', description: 'meta.aboutDescription' },
        'publications.html': { title: 'meta.titlePublications', description: 'meta.publicationsDescription' },
        'thoughts.html': { title: 'meta.titleThoughts', description: 'meta.thoughtsDescription' }
    };

    // Update the document title and meta description of the current page
    function updateDocumentTitle(translations) {
        const page = window.location.pathname.split('/').pop() || 'index.html';
        const keys = PAGE_META[page];
        if (!keys) return;

        const title = keys.title && getNestedValue(translations, keys.title);
        if (title) {
            document.title = title;
        }

        const description = keys.description && getNestedValue(translations, keys.description);
        const metaDescription = document.querySelector('meta[name="description"]');
        if (description && metaDescription) {
            metaDescription.setAttribute('content', description);
        }
    }

    // Update UI to reflect current language
    function updateLanguageUI(lang) {
        const langSpans = document.querySelectorAll('.language-selector span[data-lang]');
        langSpans.forEach(span => {
            const spanLang = span.getAttribute('data-lang');
            // Remove all active classes
            span.classList.remove('active-en', 'active-cat', 'active-dk');

            // Add appropriate active class if this is the selected language
            if (spanLang === lang) {
                span.classList.add(`active-${lang}`);
            }
        });
    }

    // Switch language
    async function switchLanguage(lang) {
        localStorage.setItem('language', lang);
        updateLanguageUI(lang);

        const translations = await loadTranslations(lang);
        if (translations) {
            currentTranslations = translations;
            applyTranslations(translations);
        }
    }

    // Initialize language
    async function initLanguage() {
        const savedLang = localStorage.getItem('language') || 'en';
        updateLanguageUI(savedLang);

        const translations = await loadTranslations(savedLang);
        if (translations) {
            currentTranslations = translations;
            applyTranslations(translations);
        }
    }

    // Set up language selector when DOM is ready
    function setupLanguageSelector() {
        const langSpans = document.querySelectorAll('.language-selector span[data-lang]');

        langSpans.forEach(span => {
            span.addEventListener('click', function() {
                const lang = this.getAttribute('data-lang');
                switchLanguage(lang);
            });
        });
    }

    // Let pages translate content they add after load
    window.i18n = {
        apply: root => applyTranslations(currentTranslations, root)
    };

    // Initialize when DOM is ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            initLanguage();
            setupLanguageSelector();
        });
    } else {
        initLanguage();
        setupLanguageSelector();
    }
})();
