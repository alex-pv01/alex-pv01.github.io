// A paper's project page (papers/*.html): the button that copies the BibTeX
document.querySelectorAll('.bibtex .copy').forEach(button => {
    button.addEventListener('click', async () => {
        const text = button.parentElement.querySelector('pre').textContent;
        try {
            await navigator.clipboard.writeText(text);
            button.textContent = 'Copied';
        } catch (error) {
            // no clipboard (an old browser, or a page not served over https):
            // select the text instead, for the reader to copy
            const range = document.createRange();
            range.selectNodeContents(button.parentElement.querySelector('pre'));
            getSelection().removeAllRanges();
            getSelection().addRange(range);
            button.textContent = 'Selected';
        }
        setTimeout(() => { button.textContent = 'Copy'; }, 2000);
    });
});
