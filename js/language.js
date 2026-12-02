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

    // A page names the translation keys of its title and meta description on
    // <html>: data-i18n-title="meta.titlePublications" data-i18n-description="...".
    // Pages without them (the posts) keep their own.
    function updateDocumentTitle(translations) {
        const keys = document.documentElement.dataset;

        const title = keys.i18nTitle && getNestedValue(translations, keys.i18nTitle);
        if (title) {
            document.title = title;
        }

        const description = keys.i18nDescription && getNestedValue(translations, keys.i18nDescription);
        const metaDescription = document.querySelector('meta[name="description"]');
        if (description && metaDescription) {
            metaDescription.setAttribute('content', description);
        }
    }

    // The language codes of the page, for <html lang>
    const LANG_CODES = { en: 'en', cat: 'ca', dk: 'da' };

    // Update UI to reflect current language
    function updateLanguageUI(lang) {
        document.documentElement.lang = LANG_CODES[lang] || 'en';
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
