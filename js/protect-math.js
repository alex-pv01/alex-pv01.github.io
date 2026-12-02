// Maths is set aside before Markdown runs, so that marked does not read its
// backslashes, underscores and asterisks (\\ would lose a backslash, \{ its
// backslash, a_1 b_1 and f^* would turn into emphasis), then put back for
// MathJax with delimiters only maths can have:
//   $$...$$                    -> \[...\]  display
//   \begin{env}...\end{env}    -> as written, numbered by MathJax
//   $...$                      -> \(...\)  inline
//   \ref{...}, \eqref{...}     -> as written
//   \$                         -> a dollar sign
// An inline $ opens only before a non-space and closes only after a
// non-space, not before a digit (Pandoc's rule): "$5 and $10" stays text.
// Code spans and fenced code blocks are left as they are.
window.protectMath = function (markdown) {
    const kept = [];
    const keep = text => `MATHPLACEHOLDER${kept.push(text) - 1}END`;
    const code = /(^```[^\n]*\n[\s\S]*?^```[ \t]*$|^~~~[^\n]*\n[\s\S]*?^~~~[ \t]*$|`[^`\n]+`)/m;

    const text = markdown.split(new RegExp(code.source, 'gm')).map((part, i) => {
        if (i % 2 === 1) return part;   // code
        return part
            .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => keep(`\\[${tex}\\]`))
            .replace(/\\begin\{([a-zA-Z*]+)\}[\s\S]*?\\end\{\1\}/g, env => keep(env))
            .replace(/\\(?:eq)?ref\{[^}]*\}/g, ref => keep(ref))
            .replace(/\\\$/g, () => keep('$'))
            .replace(/\$(?=\S)((?:[^$\\\n]|\\[\s\S]|\n(?!\n))+?)(?<=\S)\$(?!\d)/g, (_, tex) => keep(`\\(${tex}\\)`));
    }).join('');

    const escape = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    return {
        text,
        restore: html => html.replace(/MATHPLACEHOLDER(\d+)END/g, (_, i) => escape(kept[+i])),
    };
};
